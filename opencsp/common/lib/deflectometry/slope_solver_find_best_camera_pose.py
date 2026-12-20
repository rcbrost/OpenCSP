import numpy as np
from scipy.spatial.transform import Rotation

from opencsp.app.sofast.lib.SpatialOrientation import SpatialOrientation
from opencsp.common.lib.deflectometry.slope_solver_compute_pose_alignment_error import (
    adjust_camera_pose_preserving_aim_and_distance,
    compute_pose_alignment_error_for_proposed_camera_adjustment,
)
from opencsp.common.lib.deflectometry.SlopeSolverDataDebug import SlopeSolverDataDebug
import opencsp.common.lib.deflectometry.SlopeSolver_diagnostic_output as ssdo
from opencsp.common.lib.geometry.Uxyz import Uxyz
from opencsp.common.lib.geometry.Vxyz import Vxyz
import opencsp.common.lib.tool.log_tools as lt


def optimize_camera_pose_preserving_aim_and_distance(
    r_cam_optic_input: Rotation,
    v_cam_optic_cam_input: Vxyz,
    orientation: SpatialOrientation,
    vxyz_corners_sfc: Vxyz,
    u_facet_centroid_normal: Uxyz,
    v_align_point_optic: Vxyz,
    dist_optic_screen: float,
    mask_processed: np.ndarray,
    search_spiral: list[tuple[int, int, float]],
    search_camera_pose_control_list: list[dict],
    loop_idx: int,
    loop_record_list: list[dict],
    debug: SlopeSolverDataDebug,
    parent_loop_record: list[dict],
):

    # &&&& DELETE-SCAFFOLDING -- WHERE SHOULD THIS COMENT BLOCK GO?
    #
    # &&&& DELETE-SCAFFOLDING -- FLESH OUT AND FINISH THIS COMENT BLOCK
    #
    # &&&& DELETE-SCAFFOLDING -- DISCUSS SCIPY APPROACH, USING SCIPY.OPTIMIZE.MINIMIZE (SEE IMPORTS).  WHY IT FAILED DUE TO (A) UNDERLYING FUNCTION WAS NOT WELL-DEFINED OUTISDE OF SMALL WINDOW, AS ALL POINTS COULD DISAPPEAR, CAUSING A DIVIDE-BY-ZERO ERROR.  (B) UNDERLYING FUNCTION WAS NOT MONOTONIC -- AS POINTS EXITED IMAGE, DISTANCES COULD GET SMALLER. (C) SCIPY WOULD PRODUCE A LARGE STEP, E.G. DX=1.0 M, WHICH HIT THESE PROBLEMS. (D) NOTE THAT FUNCTION HAD DIFFERENT UNITS -- RMS IS IN PIXEL SPACE, BUT (DX,DY,DTHETA) ARE IN METERS AND RADIANS.
    #
    # &&&& DELETE-SCAFFOLDING -- DISCUSS OPENCV APPROACH, USING cv2.estimateAffinePartial2D (GOOGLE SEARCH "REGISTERING TWO IMAGES TRANSLATION AND ROTATION"). WHY IT WOULD FAIL -- IT SOLVES PROBLEM PURELY IN PIXEL SPACE, BUT (DX,DY,DTHETA) ARE IN 3-D SPACE, WITH DIFFERENT UNITS. THE RESULTING POSE REGISTRATION IN PIXEL SPACE WOULD NOT GIVE A RESULT THAT COULD IMMEDIATELY BE USED.  IT WOULD NEED TO BE CONVERTED TO (DX,DY,DTHETA), WHICH IS NOT STRAIGHTFORWARD.  FURTHER, THE SHAPE OF THE MOVING REPROJECTED IMAGE IS NOT CONSTANT.  DUE TO PARALLAX EFFECTS AND UNEQUAL CAMERA-TO-MIRROR DISTANCES, IT MORPHS SHAPE AS (DX,DY,DTHETA) CHANGES, BUT AN IMAGE REGISTRATION APPRAOCH DOES NOT RECOGNIZE THIS.
    #
    # &&&& DELETE-SCAFFOLDING -- DISCUSS CUSTOM APPROACH, USED HERE. WHY IT WAS PURSUED (SEE ABOVE), AND ITS OWN WEAKNESSES.  IN PARTICULAR, THE UNDERLYING FUNCTION'S NON-MONOTONE BEHAVIOR IS A HAZARD.  THE SMALL-STEP ALGORITHM MAY PROVE VULNERABLE TO THIS, AND THUS IT MAY STILL BE WORTHWHILE TO MAKE THE UNDERLYING FUNCITON MONTONE AND RELIABLE.
    #
    # &&&& DELETE-SCAFFOLDING -- NOTE STILL MIGHT BE A MUCH BETTER SOLUTION. LIST AS A SOFAST ISSUE.
    #
    # We seek the (dx,dy,dtheta) point which shifts the camera to minimize the error between
    # reprojected points and the mask edges.
    #
    # A Golden Section search is tempting (https://en.wikipedia.org/wiki/Golden-section_search),
    # because it is simple, reliable, and robust -- like binary search.  But this will break
    # down when multiple degrees of freedom are considered.  For example, consider a well-behaved
    # problem where a fairly symmetric paraboloid is the shape of the function to find the minimum.
    # Using a single-degree of freedom Golden Section search on x and y won't converge to the
    # minimum, but a secussesive series of alternating degrees of freedom could -- eventually.
    # Adding a third rotational degree of freedom further compliates things.  But reasoning
    # about this search becomes more difficult in challenging cases, such as a search space
    # with a shape that is effectievly similar to a parbolioid with strong astigmatism
    # that is rotated slightly.
    #
    # This is further complicated by the unusual nature of the search space gradients, since
    # the scale factor between pixels and 3-d world motions is an unkown factor which is
    # not even constant across points, due to differences in camera-to-object distance.
    # Thus we'll use a general-purpose minimizaiton approach, which considers all three
    # degrees of freedom (x,y,theta) simultaneously, and does not require a gradient
    # function.  Due to the underlying mathematical complexity, we'll prefer a simple,
    # more robust algorithmic method.
    #
    # # &&&& DELETE-SCAFFOLDING -- SCIPY APPROACH. DEPRECATED (SEE ABOVE).
    # #
    # # See https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.minimize.html
    # #
    # # Calculate scale so that align-point to screen matches measurement
    # args = (r_cam_optic_input, v_cam_optic_cam_input, orientation, vxyz_corners_sfc, mask_processed, search_spiral)
    # out = minimize(
    #     self.compute_pose_alignment_error_for_proposed_camera_adjustment, np.array([0.0, 0.0, 0.0]), args=args
    # )
    # optimal_dx_dy_dtheta_array = out.x[0]
    #         # Calculate scale so that align-point to screen matches measurement
    #         args = (
    #             dist_optic_screen,
    #             v_align_point_optic,
    #             v_optic_cam_optic,
    #             v_optic_screen_optic,
    #             v_meas_pts_surf_int_optic,
    #         )
    #         out = minimize(sf2.dist_optic_screen_error, np.array([1.0]), args=args)
    #         scale = out.x[0]

    # Determine whether to draw before/after diagnostic figures.
    draw_before_after_plots = False
    if (debug.diagnostic_level >= ssdo.DIAGNOSTIC_MAIN) or (
        (debug.diagnostic_level >= ssdo.DIAGNOSTIC_KEY) and parent_loop_record["is_key"]
    ):
        draw_before_after_plots = True

    current_best_dx = 0.0  # m
    current_best_dy = 0.0  # m
    current_best_dtheta = 0.0  # radians
    current_best_dx_dy_dtheta = (current_best_dx, current_best_dy, current_best_dtheta)
    current_best_rms_error, current_best_dist_optic_screen = (
        compute_pose_alignment_error_for_proposed_camera_adjustment(
            current_best_dx_dy_dtheta,
            r_cam_optic_input,
            v_cam_optic_cam_input,
            orientation,
            vxyz_corners_sfc,
            u_facet_centroid_normal,
            v_align_point_optic,
            dist_optic_screen,
            mask_processed,
            search_spiral,
            output_debug_figure=draw_before_after_plots,
            debug_figure_status_str='Before ',
            debug=debug,
        )
    )
    # Summarize pose improvement.  Since this is fine-detail information, only print for full diagnostics.
    if debug.diagnostic_level > ssdo.DIAGNOSTIC_ALL:
        lt.info(
            f'In optimize_camera_pose_preserving_aim_and_distance(), current_best_dx_dy_dtheta={current_best_dx_dy_dtheta}; current_best_rms_error={current_best_rms_error}pix; current_best_dist_optic_screen={current_best_dist_optic_screen:.4f}'
        )

    # Search for best translation of distance r and rotation of step dtheta_step.
    subloop_idx = 1
    for search_camera_pose_control in search_camera_pose_control_list:
        current_best_dx_dy_dtheta, current_best_rms_error, current_best_dist_optic_screen = (
            search_for_best_camera_translation_and_rotation(
                current_best_dx_dy_dtheta,
                current_best_rms_error,
                current_best_dist_optic_screen,
                search_camera_pose_control["r"],
                search_camera_pose_control["beta_step"],
                search_camera_pose_control["dtheta_step"],
                search_camera_pose_control["abs_max_delta_dtheta"],
                r_cam_optic_input,
                v_cam_optic_cam_input,
                orientation,
                vxyz_corners_sfc,
                u_facet_centroid_normal,
                v_align_point_optic,
                dist_optic_screen,
                mask_processed,
                search_spiral,
                loop_idx,
                subloop_idx,
                loop_record_list,
                debug,
            )
        )
        subloop_idx += 1

    # Report the final search outcome.
    # Since this is detailed information about the outcome of a main step, print for main-level diagnostics or above.
    if debug.diagnostic_level >= ssdo.DIAGNOSTIC_MAIN:
        lt.info(
            f'In optimize_camera_pose_preserving_aim_and_distance(), final best_dx_dy_dtheta={current_best_dx_dy_dtheta}; final best_rms_error={current_best_rms_error:.4f}pix'
        )
    if draw_before_after_plots:
        # Force output of diagnostic figure, which requires some recomputation.
        # Don't capture the returned values.
        compute_pose_alignment_error_for_proposed_camera_adjustment(
            current_best_dx_dy_dtheta,
            r_cam_optic_input,
            v_cam_optic_cam_input,
            orientation,
            vxyz_corners_sfc,
            u_facet_centroid_normal,
            v_align_point_optic,
            dist_optic_screen,
            mask_processed,
            search_spiral,
            output_debug_figure=draw_before_after_plots,
            debug_figure_status_str='After ',
            debug=debug,
        )

    # Return.
    return current_best_dx_dy_dtheta, current_best_rms_error, current_best_dist_optic_screen


# Camera Translation and Rotation
def search_for_best_camera_translation_and_rotation(
    current_best_dx_dy_dtheta: tuple[float, float, float],
    current_best_rms_error: float,
    current_best_dist_optic_screen: float,
    r: float,
    beta_step: float,
    dtheta_step: float,
    abs_max_delta_dtheta: float,
    r_cam_optic_input: Rotation,
    v_cam_optic_cam_input: Vxyz,
    orientation: SpatialOrientation,
    vxyz_corners_sfc: Vxyz,
    u_facet_centroid_normal: Uxyz,
    v_align_point_optic: Vxyz,
    dist_optic_screen: float,
    mask_processed: np.ndarray,
    search_spiral: list[tuple[int, int, float]],
    loop_idx: int,
    subloop_idx: int,
    loop_record_list: list[dict],
    debug: SlopeSolverDataDebug = SlopeSolverDataDebug(),
):
    # Search for best translation of distance r.
    subsubloop_idx = 1
    current_best_dx_dy_dtheta, current_best_rms_error, current_best_dist_optic_screen = (
        search_for_best_camera_translation_of_distance_r(
            current_best_dx_dy_dtheta,
            current_best_rms_error,
            current_best_dist_optic_screen,
            r,
            beta_step,
            r_cam_optic_input,
            v_cam_optic_cam_input,
            orientation,
            vxyz_corners_sfc,
            u_facet_centroid_normal,
            v_align_point_optic,
            dist_optic_screen,
            mask_processed,
            search_spiral,
            loop_idx,
            subloop_idx,
            subsubloop_idx,
            loop_record_list,
            debug,
        )
    )
    # Search for best rotation of step dtheta_step.
    subsubloop_idx += 1
    current_best_dx_dy_dtheta, current_best_rms_error, current_best_dist_optic_screen = (
        search_for_best_camera_rotation_of_dtheta_step(
            current_best_dx_dy_dtheta,
            current_best_rms_error,
            current_best_dist_optic_screen,
            dtheta_step,
            abs_max_delta_dtheta,
            r_cam_optic_input,
            v_cam_optic_cam_input,
            orientation,
            vxyz_corners_sfc,
            u_facet_centroid_normal,
            v_align_point_optic,
            dist_optic_screen,
            mask_processed,
            search_spiral,
            loop_idx,
            subloop_idx,
            subsubloop_idx,
            loop_record_list,
            debug,
        )
    )
    # Return.
    return current_best_dx_dy_dtheta, current_best_rms_error, current_best_dist_optic_screen


# Camera Translation
def search_for_best_camera_translation_of_distance_r(
    current_best_dx_dy_dtheta: tuple[float, float, float],
    current_best_rms_error: float,
    current_best_dist_optic_screen: float,
    r: float,
    beta_step: float,
    r_cam_optic_input: Rotation,
    v_cam_optic_cam_input: Vxyz,
    orientation: SpatialOrientation,
    vxyz_corners_sfc: Vxyz,
    u_facet_centroid_normal: Uxyz,
    v_align_point_optic: Vxyz,
    dist_optic_screen: float,
    mask_processed: np.ndarray,
    search_spiral: list[tuple[int, int, float]],
    loop_idx: int,
    subloop_idx: int,
    subsubloop_idx: int,
    loop_record_list: list[dict],
    debug: SlopeSolverDataDebug = SlopeSolverDataDebug(),
):
    while True:
        current_best_dx_dy_dtheta, current_best_rms_error, current_best_dist_optic_screen, better_solution_found = (
            find_best_camera_translation_of_distance_r(
                current_best_dx_dy_dtheta,
                current_best_rms_error,
                current_best_dist_optic_screen,
                r,
                beta_step,
                r_cam_optic_input,
                v_cam_optic_cam_input,
                orientation,
                vxyz_corners_sfc,
                u_facet_centroid_normal,
                v_align_point_optic,
                dist_optic_screen,
                mask_processed,
                search_spiral,
                debug,
            )
        )
        subloop_record = {
            "loop_idx": loop_idx,
            "subloop_idx": subloop_idx,
            "subsubloop_idx": subsubloop_idx,
            "is_key": False,  # We don't allow subloop iterationsto be key, only before/after.
            "loop_action_list": ["find_best_camera_translation_of_distance_r"],
            "r": r,
            "beta_step": beta_step,
            "current_best_dx_dy_dtheta": current_best_dx_dy_dtheta,
            "pose_rms": current_best_rms_error,
            "pose_dist_optic_screen": current_best_dist_optic_screen,
            "better_solution_found": better_solution_found,
        }
        loop_record_list.append(subloop_record)
        # Report lateral search progress.  Since this is fine-detail information, only print for full diagnostics.
        if debug.diagnostic_level >= ssdo.DIAGNOSTIC_ALL:
            lt.info(
                f'In optimize_camera_pose_preserving_aim_and_distance(), after trans r={r}m, '
                f'best_dx_dy_dth = ({current_best_dx_dy_dtheta[0]:.3f}, {current_best_dx_dy_dtheta[1]:.3f}, {np.degrees(current_best_dx_dy_dtheta[2]):.4f}, ), '
                f'best_rms = {current_best_rms_error:.5f}, '
                f'better_found = {better_solution_found}'
            )
        if not better_solution_found:
            break
        else:
            subsubloop_idx += 1

    # Diagnostic output result of translation search.
    if debug.diagnostic_level >= ssdo.DIAGNOSTIC_ALL:
        # Force output of diagnostic figure, which requires some recomputation.
        # Don't capture the returned values.
        compute_pose_alignment_error_for_proposed_camera_adjustment(
            current_best_dx_dy_dtheta,
            r_cam_optic_input,
            v_cam_optic_cam_input,
            orientation,
            vxyz_corners_sfc,
            u_facet_centroid_normal,
            v_align_point_optic,
            dist_optic_screen,
            mask_processed,
            search_spiral,
            output_debug_figure=True,
            debug_figure_status_str=f'r={r}m ',
            debug=debug,
        )
    # Return.
    return current_best_dx_dy_dtheta, current_best_rms_error, current_best_dist_optic_screen


def find_best_camera_translation_of_distance_r(
    current_best_dx_dy_dtheta: tuple[float, float, float],
    current_best_rms_error: float,
    current_best_dist_optic_screen: float,
    r: float,
    beta_step: float,
    r_cam_optic_input: Rotation,
    v_cam_optic_cam_input: Vxyz,
    orientation: SpatialOrientation,
    vxyz_corners_sfc: Vxyz,
    u_facet_centroid_normal: Uxyz,
    v_align_point_optic: Vxyz,
    dist_optic_screen: float,
    mask_processed: np.ndarray,
    search_spiral: list[tuple[int, int, float]],
    debug: SlopeSolverDataDebug = SlopeSolverDataDebug(),
):
    current_best_dx = current_best_dx_dy_dtheta[0]
    current_best_dy = current_best_dx_dy_dtheta[1]
    current_best_dtheta = current_best_dx_dy_dtheta[2]
    beta = 0.0  # radians
    beta_limit = 2.0 * np.pi
    better_solution_found = False
    while beta < beta_limit:
        delta_dx = r * np.cos(beta)
        delta_dy = r * np.sin(beta)
        delta_dtheta = 0.0
        this_dx = current_best_dx + delta_dx
        this_dy = current_best_dy + delta_dy
        this_dtheta = current_best_dtheta + delta_dtheta
        this_dx_dy_dtheta = (this_dx, this_dy, this_dtheta)
        this_rms_error, this_dist_optic_screen_adjusted = compute_pose_alignment_error_for_proposed_camera_adjustment(
            this_dx_dy_dtheta,
            r_cam_optic_input,
            v_cam_optic_cam_input,
            orientation,
            vxyz_corners_sfc,
            u_facet_centroid_normal,
            v_align_point_optic,
            dist_optic_screen,
            mask_processed,
            search_spiral,
            output_debug_figure=False,  # Change to True for in-loop progress figures.
            debug_figure_status_str=f'r={r}m ',
            debug=debug,
        )
        # # Keep for detailed testing.
        # if debug.diagnostic_level > ssdo.DIAGNOSTIC_NONE:
        #     lt.info(
        #         f'In find_best_camera_translation_of_distance_r(), r={r}m; beta={np.degrees(beta):.2f}; this_dx_dy_dtheta={this_dx_dy_dtheta}; this_rms={this_rms_error}pix'
        #     )
        if this_rms_error < current_best_rms_error:
            if better_solution_found == False:
                # We have a better solution, and we haven't seen another one during this loop.
                better_dx_dy_dtheta = this_dx_dy_dtheta
                better_rms_error = this_rms_error
                better_dist_optic_screen_adjusted = this_dist_optic_screen_adjusted
                better_solution_found = True
            elif this_rms_error < better_rms_error:
                # We have a better solution than the better solution previously found in this loop.
                better_dx_dy_dtheta = this_dx_dy_dtheta
                better_rms_error = this_rms_error
                better_dist_optic_screen_adjusted = this_dist_optic_screen_adjusted
            else:
                # No action required.
                pass
        # Increment loop variable.
        beta += beta_step
    # If a better solution was found, update our current best.
    # Note that we didn't do this sooner, because the current best was used
    # to compute the relative positions.
    if better_solution_found == True:
        current_best_dx_dy_dtheta = better_dx_dy_dtheta
        current_best_rms_error = better_rms_error
        current_best_dist_optic_screen = better_dist_optic_screen_adjusted

    # Return.
    return current_best_dx_dy_dtheta, current_best_rms_error, current_best_dist_optic_screen, better_solution_found


# Camera Rotation
def search_for_best_camera_rotation_of_dtheta_step(
    current_best_dx_dy_dtheta: tuple[float, float, float],
    current_best_rms_error: float,
    current_best_dist_optic_screen: float,
    dtheta_step: float,
    abs_max_delta_dtheta: float,
    r_cam_optic_input: Rotation,
    v_cam_optic_cam_input: Vxyz,
    orientation: SpatialOrientation,
    vxyz_corners_sfc: Vxyz,
    u_facet_centroid_normal: Uxyz,
    v_align_point_optic: Vxyz,
    dist_optic_screen: float,
    mask_processed: np.ndarray,
    search_spiral: list[tuple[int, int, float]],
    loop_idx: int,
    subloop_idx: int,
    subsubloop_idx: int,
    loop_record_list: list[dict],
    debug: SlopeSolverDataDebug = SlopeSolverDataDebug(),
):
    while True:
        current_best_dx_dy_dtheta, current_best_rms_error, current_best_dist_optic_screen, better_solution_found = (
            find_best_camera_rotation_of_dtheta_step(
                current_best_dx_dy_dtheta,
                current_best_rms_error,
                current_best_dist_optic_screen,
                dtheta_step,
                abs_max_delta_dtheta,
                r_cam_optic_input,
                v_cam_optic_cam_input,
                orientation,
                vxyz_corners_sfc,
                u_facet_centroid_normal,
                v_align_point_optic,
                dist_optic_screen,
                mask_processed,
                search_spiral,
                debug,
            )
        )
        subloop_record = {
            "loop_idx": loop_idx,
            "subloop_idx": subloop_idx,
            "subsubloop_idx": subsubloop_idx,
            "is_key": False,  # We don't allow subloop iterationsto be key, only before/after.
            "loop_action_list": ["find_best_camera_rotation_of_dtheta_step"],
            "dtheta_step": dtheta_step,
            "abs_max_delta_dtheta": abs_max_delta_dtheta,
            "current_best_dx_dy_dtheta": current_best_dx_dy_dtheta,
            "pose_rms": current_best_rms_error,
            "pose_dist_optic_screen": current_best_dist_optic_screen,
            "better_solution_found": better_solution_found,
        }
        loop_record_list.append(subloop_record)
        # Report lateral search progress.  Since this is fine-detail information, only print for full diagnostics.
        if debug.diagnostic_level >= ssdo.DIAGNOSTIC_ALL:
            lt.info(
                f'In optimize_camera_pose_preserving_aim_and_distance(), after rot dth_step={np.degrees(dtheta_step)}deg, '
                f'best_dx_dy_dth = ({current_best_dx_dy_dtheta[0]:.3f}, {current_best_dx_dy_dtheta[1]:.3f}, {np.degrees(current_best_dx_dy_dtheta[2]):.4f}, ), '
                f'best_rms = {current_best_rms_error:.5f}, '
                f'better_found = {better_solution_found}'
            )
        if not better_solution_found:
            break
        else:
            subsubloop_idx += 1

    # Diagnostic output result of translation search.
    if debug.diagnostic_level >= ssdo.DIAGNOSTIC_ALL:
        # Force output of diagnostic figure, which requires some recomputation.
        # Don't capture the returned values.
        compute_pose_alignment_error_for_proposed_camera_adjustment(
            current_best_dx_dy_dtheta,
            r_cam_optic_input,
            v_cam_optic_cam_input,
            orientation,
            vxyz_corners_sfc,
            u_facet_centroid_normal,
            v_align_point_optic,
            dist_optic_screen,
            mask_processed,
            search_spiral,
            output_debug_figure=True,
            debug_figure_status_str=f'dth_step={np.degrees(dtheta_step)}deg ',
            debug=debug,
        )

    # Return.
    return current_best_dx_dy_dtheta, current_best_rms_error, current_best_dist_optic_screen


def find_best_camera_rotation_of_dtheta_step(
    current_best_dx_dy_dtheta: tuple[float, float, float],
    current_best_rms_error: float,
    current_best_dist_optic_screen: float,
    dtheta_step: float,
    abs_max_delta_dtheta: float,
    r_cam_optic_input: Rotation,
    v_cam_optic_cam_input: Vxyz,
    orientation: SpatialOrientation,
    vxyz_corners_sfc: Vxyz,
    u_facet_centroid_normal: Uxyz,
    v_align_point_optic: Vxyz,
    dist_optic_screen: float,
    mask_processed: np.ndarray,
    search_spiral: list[tuple[int, int, float]],
    debug: SlopeSolverDataDebug = SlopeSolverDataDebug(),
):
    current_best_dx = current_best_dx_dy_dtheta[0]
    current_best_dy = current_best_dx_dy_dtheta[1]
    current_best_dtheta = current_best_dx_dy_dtheta[2]

    # Search in positive direction.
    better_solution_found = False
    delta_dtheta = 0.0
    while delta_dtheta < abs_max_delta_dtheta:
        delta_dx = 0.0
        delta_dy = 0.0
        # We started at 0.0, which has already been checked.
        # So increment the loop variable at the top of the loop.
        delta_dtheta += dtheta_step
        this_dx = current_best_dx + delta_dx
        this_dy = current_best_dy + delta_dy
        this_dtheta = current_best_dtheta + delta_dtheta
        this_dx_dy_dtheta = (this_dx, this_dy, this_dtheta)
        this_rms_error, this_dist_optic_screen_adjusted = compute_pose_alignment_error_for_proposed_camera_adjustment(
            this_dx_dy_dtheta,
            r_cam_optic_input,
            v_cam_optic_cam_input,
            orientation,
            vxyz_corners_sfc,
            u_facet_centroid_normal,
            v_align_point_optic,
            dist_optic_screen,
            mask_processed,
            search_spiral,
            output_debug_figure=False,  # Change to True for in-loop progress figures.
            debug_figure_status_str=f'dth_step={np.degrees(dtheta_step)}deg ',
            debug=debug,
        )
        # # Keep for detailed testing.
        # if debug.diagnostic_level > ssdo.DIAGNOSTIC_NONE:
        #     lt.info(
        #         f'In find_best_camera_rotation_of_dtheta_step(), delta_dth={np.degrees(delta_dtheta):.2f}; this_dx_dy_dth={this_dx_dy_dtheta}; this_rms={this_rms_error}pix'
        #     )
        if this_rms_error < current_best_rms_error:
            if better_solution_found is False:
                # We have a better solution, and we haven't seen another one during this loop.
                better_dx_dy_dtheta = this_dx_dy_dtheta
                better_rms_error = this_rms_error
                better_dist_optic_screen_adjusted = this_dist_optic_screen_adjusted
                better_solution_found = True
            elif this_rms_error < better_rms_error:
                # We have a better solution than the better solution previously found in this loop.
                better_dx_dy_dtheta = this_dx_dy_dtheta
                better_rms_error = this_rms_error
                better_dist_optic_screen_adjusted = this_dist_optic_screen_adjusted
            else:
                # Our rms error function has some noise, due to the disappearance and
                # appearance of matching points.  So even if we have found a better
                # solution, we'll keep going until we hit the search window limit.
                pass
    # If a better solution was found, update our current best.
    # Note that we didn't do this sooner, because the current best was used
    # to compute the relative positions.
    if better_solution_found is True:
        current_best_dx_dy_dtheta = better_dx_dy_dtheta
        current_best_rms_error = better_rms_error
        current_best_dist_optic_screen = better_dist_optic_screen_adjusted

    # Search in negative direction.
    delta_dtheta = 0.0
    while delta_dtheta > -abs_max_delta_dtheta:
        delta_dx = 0.0
        delta_dy = 0.0
        # We started at 0.0, which has already been checked.
        # So increment the loop variable at the top of the loop.
        delta_dtheta -= dtheta_step
        this_dx = current_best_dx + delta_dx
        this_dy = current_best_dy + delta_dy
        this_dtheta = current_best_dtheta + delta_dtheta
        this_dx_dy_dtheta = (this_dx, this_dy, this_dtheta)
        this_rms_error, this_dist_optic_screen_adjusted = compute_pose_alignment_error_for_proposed_camera_adjustment(
            this_dx_dy_dtheta,
            r_cam_optic_input,
            v_cam_optic_cam_input,
            orientation,
            vxyz_corners_sfc,
            u_facet_centroid_normal,
            v_align_point_optic,
            dist_optic_screen,
            mask_processed,
            search_spiral,
            output_debug_figure=False,  # Change to True for in-loop progress figures.
            debug_figure_status_str=f'dth_step={np.degrees(dtheta_step)}deg ',
            debug=debug,
        )
        # # Keep for detailed testing.
        # if debug.diagnostic_level > ssdo.DIAGNOSTIC_NONE:
        #     lt.info(
        #         f'In find_best_camera_rotation_of_dtheta_step(), delta_dth={np.degrees(delta_dtheta):.2f}; this_dx_dy_dth={this_dx_dy_dtheta}; this_rms={this_rms_error}pix'
        #     )
        if this_rms_error < current_best_rms_error:
            if better_solution_found is False:
                # We have a better solution, and we haven't seen another one during this loop.
                better_dx_dy_dtheta = this_dx_dy_dtheta
                better_rms_error = this_rms_error
                better_dist_optic_screen_adjusted = this_dist_optic_screen_adjusted
                better_solution_found = True
            elif this_rms_error < better_rms_error:
                # We have a better solution than the better solution previously found in this loop.
                better_dx_dy_dtheta = this_dx_dy_dtheta
                better_rms_error = this_rms_error
                better_dist_optic_screen_adjusted = this_dist_optic_screen_adjusted
            else:
                # Our rms error function has some noise, due to the disappearance and
                # appearance of matching points.  So even if we have found a better
                # solution, we'll keep going until we hit the search window limit.
                pass
    # If a better solution was found, update our current best.
    # Note that we didn't do this sooner, because the current best was used
    # to compute the relative positions.
    if better_solution_found == True:
        current_best_dx_dy_dtheta = better_dx_dy_dtheta
        current_best_rms_error = better_rms_error
        current_best_dist_optic_screen = better_dist_optic_screen_adjusted

    # Return.
    return current_best_dx_dy_dtheta, current_best_rms_error, current_best_dist_optic_screen, better_solution_found


def find_best_camera_pose_preserving_aim_and_distance(
    r_cam_optic_in_loop: Rotation,
    v_cam_optic_cam_in_loop: Vxyz,
    original_orientation: SpatialOrientation,
    vxyz_corners_sfc: Vxyz,
    u_facet_centroid_normal: Uxyz,
    v_align_point_optic: Vxyz,
    dist_optic_screen: float,
    mask_processed: np.ndarray,
    search_spiral: list[tuple[int, int, float]],
    search_camera_pose_control_list: list[dict],
    loop_idx: int,
    loop_record_list: list[dict],
    debug: SlopeSolverDataDebug,
    parent_loop_record: list[dict],
):
    optimized_dx_dy_dtheta, camera_view_alignment_rms_error, camera_view_dist_optic_screen = (
        optimize_camera_pose_preserving_aim_and_distance(
            r_cam_optic_in_loop,
            v_cam_optic_cam_in_loop,
            original_orientation,
            vxyz_corners_sfc,
            u_facet_centroid_normal,
            v_align_point_optic,
            dist_optic_screen,
            mask_processed,
            search_spiral,
            search_camera_pose_control_list,
            loop_idx,
            loop_record_list,
            debug,
            parent_loop_record,
        )
    )

    r_cam_optic_adjusted, v_cam_optic_cam_adjusted, dist_optic_screen_adjusted = (
        adjust_camera_pose_preserving_aim_and_distance(
            optimized_dx_dy_dtheta,
            r_cam_optic_in_loop,
            v_cam_optic_cam_in_loop,
            original_orientation,
            u_facet_centroid_normal,
            v_align_point_optic,
            dist_optic_screen,
        )
    )
    # Check that these are the same.
    if camera_view_dist_optic_screen != dist_optic_screen_adjusted:
        lt.error(
            "In find_best_camera_pose_preserving_aim_and_distance(), camera_view_dist_optic_screen={camera_view_dist_optic_screen} and dist_optic_screen_adjusted={dist_optic_screen_adjusted} are not equal."
        )

    # Return.
    return (
        r_cam_optic_adjusted,
        v_cam_optic_cam_adjusted,
        camera_view_alignment_rms_error,
        camera_view_dist_optic_screen,
    )
