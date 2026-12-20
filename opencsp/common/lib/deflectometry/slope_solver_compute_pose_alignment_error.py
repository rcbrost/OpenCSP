import numpy as np
from scipy.spatial.transform import Rotation

import opencsp.app.sofast.lib.image_processing as ip
import opencsp.app.sofast.lib.spatial_processing as sp
from opencsp.app.sofast.lib.SpatialOrientation import SpatialOrientation
import opencsp.common.lib.deflectometry.SlopeSolver_diagnostic_output as ssdo
from opencsp.common.lib.deflectometry.SlopeSolverDataDebug import SlopeSolverDataDebug
from opencsp.common.lib.geometry.Uxyz import Uxyz
from opencsp.common.lib.geometry.Vxy import Vxy
from opencsp.common.lib.geometry.Vxyz import Vxyz


def adjust_camera_pose_preserving_aim_and_distance(
    camera_pose_dx_dy_dtheta: tuple[float, float, float],
    r_cam_optic_entering_loop: Rotation,
    v_cam_optic_cam_entering_loop: Vxyz,
    original_orientation: SpatialOrientation,
    u_facet_centroid_normal: Uxyz,
    v_align_point_optic: Vxyz,
    dist_optic_screen: float,
):
    # Desired rotation about camera optical optical axis, therefore in camera coordinates.
    r_optic_cam_entering_loop = r_cam_optic_entering_loop.inv()
    rotated_u_facet_centroid_normal = u_facet_centroid_normal.rotate(r_optic_cam_entering_loop)
    ux = rotated_u_facet_centroid_normal.x[0]
    uy = rotated_u_facet_centroid_normal.y[0]
    uz = rotated_u_facet_centroid_normal.z[0]
    axis = np.array([ux, uy, uz])
    angle = camera_pose_dx_dy_dtheta[2]
    r_cam_correction = Rotation.from_rotvec(angle * axis)  # &&&& DELETE-SCAFFOLDING -- TEMPORARY
    r_optic_cam_adjusted = r_cam_correction * r_optic_cam_entering_loop
    r_cam_optic_adjusted = r_optic_cam_adjusted.inv()
    # r_cam_optic_adjusted = r_cam_optic_entering_loop * r_cam_correction
    # r_cam_optic_adjusted = r_cam_optic_entering_loop

    r_optic_cam_entering_loop = r_cam_optic_entering_loop.inv()
    r_optic_cam_adjusted = r_cam_optic_adjusted.inv()

    v_align_point_cam_entering_loop = v_align_point_optic.rotate(r_optic_cam_entering_loop)
    v_align_point_cam_adjusted = v_align_point_optic.rotate(r_optic_cam_adjusted)
    v_align_point_shift_cam = v_align_point_cam_adjusted - v_align_point_cam_entering_loop

    # Correction directions:
    #   +x: reprojected facet vertices move right in mask image
    #   +y: reprojected facet vertices move down in mask image
    #   +z: reprojected facet vertice outline gets smaller and appears further away
    v_correction = Vxyz([camera_pose_dx_dy_dtheta[0], camera_pose_dx_dy_dtheta[1], 0.0])  # meters
    v_cam_optic_cam_adjusted = v_cam_optic_cam_entering_loop + v_correction - v_align_point_shift_cam

    v_cam_optic_cam_adjusted_2 = sp.refine_v_distance(
        v_cam_optic_cam_adjusted, dist_optic_screen, original_orientation.v_cam_screen_cam, v_align_point_cam_adjusted
    )
    # &&&& DELETE-SCAFFOLDING -- DOCUMENT IMPLICIT ASSUMPTION HERE THAT ALIGNMENT POINT AND MEASURE POINT ARE THE SAME
    v_optic_screen_entering_loop = original_orientation.v_cam_screen_cam - (
        v_cam_optic_cam_entering_loop + v_align_point_cam_entering_loop
    )
    dist_optic_screen_entering_loop = v_optic_screen_entering_loop.magnitude()[0]

    v_optic_screen_adjusted = original_orientation.v_cam_screen_cam - (
        v_cam_optic_cam_adjusted + v_align_point_cam_adjusted
    )
    dist_optic_screen_adjusted = v_optic_screen_adjusted.magnitude()[0]

    v_optic_screen_adjusted_2 = original_orientation.v_cam_screen_cam - (
        v_cam_optic_cam_adjusted_2 + v_align_point_cam_adjusted
    )
    dist_optic_screen_adjusted_2 = v_optic_screen_adjusted_2.magnitude()[0]

    # # Keep for detailed testing.
    # if debug.diagnostic_level > ssdo.DIAGNOSTIC_NONE:
    #     lt.info('In adjust_camera_pose_preserving_aim_and_distance:')
    #     lt.info('  dist_optic_screen_entering_loop   = ' + str(dist_optic_screen_entering_loop))
    #     lt.info('  dist_optic_screen_adjusted        = ' + str(dist_optic_screen_adjusted))
    #     lt.info('  dist_optic_screen_adjusted_2      = ' + str(dist_optic_screen_adjusted_2))

    # Return.
    return r_cam_optic_adjusted, v_cam_optic_cam_adjusted_2, dist_optic_screen_adjusted_2


def compute_pose_alignment_error_for_proposed_camera_adjustment(
    camera_dx_dy_dtheta: tuple[float, float, float],
    # # &&&& DELETE-SCAFFOLDING -- DELETE ONCE TESTED
    # camera_dx_dy_dtheta_array: np.ndarray,
    r_cam_optic_input: Rotation,
    v_cam_optic_cam_input: Vxyz,
    orientation: SpatialOrientation,
    vxyz_corners_sfc: Vxyz,
    u_facet_centroid_normal: Uxyz,
    v_align_point_optic: Vxyz,
    dist_optic_screen: float,
    mask_processed: np.ndarray,
    search_spiral: list[tuple[int, int, float]],
    output_debug_figure: bool,
    debug_figure_status_str: str | None = None,
    debug: SlopeSolverDataDebug = SlopeSolverDataDebug(),
):
    r_cam_optic_adjusted, v_cam_optic_cam_adjusted, dist_optic_screen_adjusted = (
        adjust_camera_pose_preserving_aim_and_distance(
            camera_dx_dy_dtheta,
            r_cam_optic_input,
            v_cam_optic_cam_input,
            orientation,
            u_facet_centroid_normal,
            v_align_point_optic,
            dist_optic_screen,
        )
    )

    # 2. Use camera model and current POSE estimate to project 3-d vertices onto image.
    vxy_corners_sfc_reproj = debug.debug_geometry.camera.project(
        vxyz_corners_sfc, r_cam_optic_adjusted.inv(), v_cam_optic_cam_adjusted
    )

    # 3. Refine projected image points by snapping onto edges in mask image.
    sfc_pt_reproj_pt_snapped_pt_list = ip.snap_points_to_nearest_edge(
        vxyz_corners_sfc, vxy_corners_sfc_reproj, mask_processed, search_spiral
    )

    # Compute alignment error.
    # This is the root-mean-square (RMS) distance of the input points (considered to be error),
    # compared to the mask edge points (considered to be truth, in this calculation).
    distance_squared_sum = 0.0
    n = 0
    for world_image_snapped in sfc_pt_reproj_pt_snapped_pt_list:
        # world_xyz = world_image_snapped[0]
        image_xy = world_image_snapped[1]
        snapped_xy = world_image_snapped[2]
        image_x = image_xy.x[0]
        image_y = image_xy.y[0]
        snapped_x = snapped_xy.x[0]
        snapped_y = snapped_xy.y[0]
        dx = snapped_x - image_x
        dy = snapped_y - image_y
        distance = np.sqrt((dx * dx) + (dy * dy))
        distance_squared_sum += distance * distance
        n += 1
    mean_distance_squared = distance_squared_sum / n
    rms = np.sqrt(mean_distance_squared)

    # Debugging output.
    # Plot reprojected points over mask image
    if (debug.diagnostic_level > ssdo.DIAGNOSTIC_NONE) and output_debug_figure:
        # vxyz_corners_sfc_matched = Vxyz.from_list([a[0] for a in sfc_pt_reproj_pt_snapped_pt_list])
        vxy_corners_sfc_reproj_matched = Vxy.from_list([a[1] for a in sfc_pt_reproj_pt_snapped_pt_list])
        vxy_corners_sfc_reproj_snap = Vxy.from_list([a[2] for a in sfc_pt_reproj_pt_snapped_pt_list])
        ssdo.reproj_snap_3(
            vxy_corners_sfc_reproj_matched,
            vxy_corners_sfc_reproj_snap,
            status_str=debug_figure_status_str,
            camera_dx_dy_dtheta=camera_dx_dy_dtheta,
            rms=rms,
            debug=debug,
        )

    # Return.
    return rms, dist_optic_screen_adjusted
