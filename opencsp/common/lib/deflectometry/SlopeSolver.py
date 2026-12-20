import copy
import warnings

import numpy as np
from scipy.spatial.transform import Rotation as Rotation

from opencsp.app.sofast.lib.DefinitionFacet import DefinitionFacet
import opencsp.app.sofast.lib.image_processing as ip
from opencsp.app.sofast.lib.SpatialOrientation import SpatialOrientation
from opencsp.common.lib.camera.Camera import Camera
import opencsp.common.lib.deflectometry.SlopeSolver_diagnostic_output as ssdo
from opencsp.common.lib.deflectometry.slope_solver_find_best_camera_pose import (
    find_best_camera_pose_preserving_aim_and_distance,
)
from opencsp.common.lib.deflectometry.SlopeSolverDataDebug import SlopeSolverDataDebug
from opencsp.common.lib.deflectometry.SlopeSolverData import SlopeSolverData
import opencsp.common.lib.deflectometry.slope_fitting_2d as sf2
from opencsp.common.lib.deflectometry.Surface2DAbstract import Surface2DAbstract
from opencsp.common.lib.geometry.Uxyz import Uxyz
from opencsp.common.lib.geometry.Vxy import Vxy
from opencsp.common.lib.geometry.Vxyz import Vxyz
from opencsp.common.lib.geometry.TransformXYZ import TransformXYZ
import opencsp.common.lib.tool.log_tools as lt


class SlopeSolver:
    """Class that solves for the surface slopes of optics in deflectometry
    systems."""

    def __init__(
        self,
        v_optic_cam_optic: Vxyz,
        u_active_pixel_pointing_optic: Uxyz,
        u_measure_pixel_pointing_optic: Uxyz,
        v_screen_points_screen: Vxyz,
        v_screen_points_facet: Vxyz,
        v_optic_screen_optic: Vxyz,
        v_align_point_optic: Vxyz,
        dist_optic_screen: float,
        surface: Surface2DAbstract,  # &&&& DELETE-SCAFFOLDING -- Surface2dParabolic INSTEAD?
        debug: SlopeSolverDataDebug = SlopeSolverDataDebug(),
    ) -> "SlopeSolver":
        """
        Initializes the slope solving object.

        Parameters
        ----------
        v_optic_cam_optic : Vxyz
            Optic to camera vector in optic coordinates.
        u_active_pixel_pointing_optic : Uxyz
            Active pixel pointing directions in optic coordinates.
        u_measure_pixel_pointing_optic : Uxyz
            Measure pixel pointing direction in optic cooridinates.
        v_screen_points_screen : Vxyz
            Positions of screen points in screen coordinates.
        v_screen_points_facet : Vxyz
            Positions of screen points in optic coordinates.
        v_optic_screen_optic : Vxyz
            Optic to screen vector in optic coordinates.
        v_align_point_optic : Vxyz
            Position of align point in optic coordinates.
        dist_optic_screen : float
            Measured optic to screen distance.
        surface : Surface2DAbstract
            2D surface definition class.
        debug: SlopeSolverDataDebug
            SlopeSolverDataDebug object for debugging.
        """
        # Store inputs in class
        self.surface = surface
        self.v_optic_cam_optic = v_optic_cam_optic
        self.u_active_pixel_pointing_optic = u_active_pixel_pointing_optic
        self.u_measure_pixel_pointing_optic = u_measure_pixel_pointing_optic
        self.v_screen_points_screen = v_screen_points_screen
        self.v_screen_points_facet = v_screen_points_facet
        self.v_optic_screen_optic = v_optic_screen_optic
        self.v_align_point_optic = v_align_point_optic
        self.dist_optic_screen = dist_optic_screen
        self.debug = debug

        # Load initialization data in surface fit object
        self.surface.set_spatial_data(
            u_active_pixel_pointing_optic,
            v_screen_points_facet,  # &&&& DELETE-SCAFFOLDING -- THIS DOESN'T MATCH CALLED ROUTINE NAME!
            v_optic_cam_optic,
            u_measure_pixel_pointing_optic,
            v_align_point_optic,
            v_optic_screen_optic,
        )

        self._data = SlopeSolverData()

    def get_data(self) -> SlopeSolverData:
        """Returns data output object"""
        return self._data

    def solve_slopes(self) -> None:
        """
        Solves the surface slopes of the optic using camera position
        and alignment transform from self.fit_surface.

        Raises
        ------
        Exception
            Raises ValueError if initial alignment has not been performed
            prior to calling this function (self.fit_surface()).

        """
        # Check alignment has been completed
        if self._data.trans_alignment is None:
            raise ValueError("Initial alignment needs to be completed before final slope fitting (self.solve_slopes).")

        # Apply alignment transforms about alignment point
        # &&&& DELETE-SCAFFOLDING -- THERE IS self.v_align_point_optic AND self.surface.v_align_point_optic.  WHY BOTH?  IS THERE A DIFFERENCE?
        # &&&& DELETE-SCAFFOLDING -- AT SOME POINT, ELIMINATE THIS REDUNDANCY/AMBIGUITY.
        trans_shift_1 = TransformXYZ.from_V(-self.surface.v_align_point_optic)
        trans_shift_2 = TransformXYZ.from_V(self.surface.v_align_point_optic)
        trans: TransformXYZ = trans_shift_2 * self._data.trans_alignment * trans_shift_1

        u_active_pixel_pointing_optic = self.u_active_pixel_pointing_optic.rotate(trans.R)
        v_screen_points_facet = trans.apply(self.v_screen_points_facet)

        # Calculate intersection points on optic surface
        v_surf_points_facet = self.surface.intersect(u_active_pixel_pointing_optic, self.surface.v_optic_cam_optic)

        # Calculate pixel slopes (assuming parabolic surface intersection)
        slopes_facet_xy = sf2.calc_slopes(v_surf_points_facet, self.surface.v_optic_cam_optic, v_screen_points_facet)

        self._data.v_surf_points_facet = v_surf_points_facet
        self._data.slopes_facet_xy = slopes_facet_xy

    def fit_surface_sf2gen3(
        self,
        facet_data: DefinitionFacet,
        camera: Camera,
        mask_processed: np.ndarray,
        orientation_before_fit_surface: SpatialOrientation,
        fit_surface_control_parameters: dict,
    ) -> None:
        """
        # &&&& DELETE-SCAFFOLDING -- FIX THIS DOCSTRING
        Performs the initial fine-tuning alignment of the facet, screen, and
        camera. Fits a surface to the calculated slope data.

        """
        # Prepare variables used in loop.
        # Calculate pixel pointing directions (camera coordinates)
        u_pixel_pointing_cam = ip.calculate_active_pixels_vectors(mask_processed, camera)
        # Construct search spiral for snapping boundary points to nearest edge.
        search_spiral = ip.construct_search_spiral(
            max_radius=fit_surface_control_parameters["search_spiral_max_radius"]
        )

        # Call the calculation loop.
        self.fit_surface_sf2gen3_loop(
            facet_data,
            camera,
            mask_processed,
            orientation_before_fit_surface,
            fit_surface_control_parameters,
            u_pixel_pointing_cam,
            search_spiral,
        )

    def fit_surface_sf2gen3_loop(
        self,
        facet_data: DefinitionFacet,
        camera: Camera,
        mask_processed: np.ndarray,
        orientation_before_fit_surface: SpatialOrientation,
        fit_surface_control_parameters: dict,
        u_pixel_pointing_cam: Uxyz,
        search_spiral: list[tuple[int, int, float]],
    ) -> None:
        # Iteratively search for a compatible solution:
        #    Stable inputs:
        #        Facet vertices V defining the facet boundary on the (x,y) plane.
        #        Camera model
        #        Mask image
        #        Pixel (x,y,z) reflection points RF on screen/target.
        #    Begin with:
        #        (a) Hypothesized surface equation COEFFS = c0, c1x, c2x2, c3y, c4xy, c5y2.
        #                z = c0 + c1x*x + c2x2*x^2 + c3y*y + c4xy*x*y + c5y2*y^2.
        #        (b) Initial camera pose estimate POSE = (R_cam,T_cam).
        #    Repeat:
        #        1. Project facet boundary vertices along z onto surface equation COEFFS ==> 3-d facet vertices V'.
        #        2. Use camera model and current POSE estimate to project 3-d vertices onto image.
        #        3. Refine projected image points by snapping onto edges in mask image.
        #        4. Use refined image points to compute a refined camera POSE'.
        #        5. Using POSE' project rays from camera to COEFFS surface, finding intersection points INT.
        #        6. Use intersection points and reflection points RF to compute surface normals at INT points.
        #        7. Using surface normals at points, compute regression fit for slope coefficients.
        #        8. Convert fit slope coefficients to new surface COEFFS' = c0', c1x', c2x2', c3y', c4xy', c5y2'.
        #    Until new COEFFS' agree with original COEFFS, up to a tolerance.

        # Fetch loop control information.
        loop_control_list = fit_surface_control_parameters["loop_control_list"]

        # Set loop variable initial values.
        loop_idx = 0
        r_cam_optic_in_loop = orientation_before_fit_surface.r_cam_optic
        v_cam_optic_cam_in_loop = orientation_before_fit_surface.v_cam_optic_cam
        vxyz_corners_in_loop = facet_data.v_facet_corners_hires

        # Keep track of loop progress.
        loop_record_0 = {
            "loop_idx": loop_idx,
            "is_key": ("key" in loop_control_list[loop_idx]),
            "loop_action_list": ["initial condition"],
            "surf_coefs": self.surface.surf_coefs,
            "slope_coefs": self.surface.slope_coefs,
            "r_cam_optic": r_cam_optic_in_loop,
            "v_cam_optic_cam": v_cam_optic_cam_in_loop,
            "pose_rms": None,
            "pose_dist_optic_screen": None,
            "vxyz_corners": vxyz_corners_in_loop,
            "vxyz_corner_change": (vxyz_corners_in_loop - vxyz_corners_in_loop),  # Zero change.
            "n_intersect": 0,
            "u_avg_fit_normal": Uxyz([0, 0, 1]),
            "u_avg_measured_normal": Uxyz([0, 0, 1]),
            "u_avg_measured_minus_fit": Uxyz([0, 0, 1]),
            "r_align_step": None,
        }
        loop_record_list = [loop_record_0]

        # Main loop.
        while True:
            # Perform loop calculation.
            vxyz_corners_sfc, ori_new = self.fit_surface_sf2gen3_loop_body(
                facet_data,
                camera,
                mask_processed,
                orientation_before_fit_surface,
                r_cam_optic_in_loop,
                v_cam_optic_cam_in_loop,
                vxyz_corners_in_loop,
                fit_surface_control_parameters,
                u_pixel_pointing_cam,
                search_spiral,
                loop_idx,
                loop_record_list,
            )

            # Summarize loop progress.
            if (
                (self.debug.diagnostic_level >= ssdo.DIAGNOSTIC_MAIN)
                or ((self.debug.diagnostic_level >= ssdo.DIAGNOSTIC_KEY) and ("key" in loop_control_list[loop_idx]))
                or ((self.debug.diagnostic_level >= ssdo.DIAGNOSTIC_SUM) and (loop_idx >= (len(loop_control_list) - 1)))
            ):
                ssdo.output_fit_surface_loop_record_tables(loop_record_list, 'fit_surface_sf2gen3')

            # Check loop termination.
            # Increment index.
            loop_idx += 1
            if loop_idx >= len(loop_control_list):
                break
            else:
                # Update loop entry values.
                vxyz_corners_in_loop = vxyz_corners_sfc
                r_cam_optic_in_loop = ori_new.r_cam_optic
                v_cam_optic_cam_in_loop = ori_new.v_cam_optic_cam

        # Update intersection points and slopes after final fit_slopes() call.
        # Convert final pixel pointing directions to optic coordinates
        u_active_pixel_pointing_optic_new = u_pixel_pointing_cam.rotate(ori_new.r_cam_optic)
        # Project final camera pixel rays and intersect with fit surface
        self.surface.v_surf_int_pts_optic = self.surface.intersect(
            u_active_pixel_pointing_optic_new, ori_new.v_optic_cam_optic
        )
        # &&&& DELETE-SCAFFOLDING -- USING self.v_screen_points_facet IS PROBABLY NOT RIGHT, BECAUSE I DON'T KNOW THAT IT HAS BEEN UPDATED TO NEW TRANSFORM
        slopes_facet_xy = sf2.calc_slopes(
            self.surface.v_surf_int_pts_optic, self.surface.v_optic_cam_optic, self.v_screen_points_facet
        )

        # Store loop results
        self._data.surf_coefs_facet = self.surface.surf_coefs
        self._data.slope_coefs_facet = self.surface.slope_coefs
        self._data.trans_alignment = TransformXYZ.identity()  # &&&& DELETE-SCAFFOLDING -- ELIMINATE THIS?  MULTI-FACET?
        self._data.v_surf_points_facet = self.surface.v_surf_int_pts_optic
        self._data.slopes_facet_xy = slopes_facet_xy

    def fit_surface_sf2gen3_loop_body(
        self,
        facet_data: DefinitionFacet,
        camera: Camera,
        mask_processed: np.ndarray,
        orientation_before_fit_surface: SpatialOrientation,
        r_cam_optic_in_loop: Rotation,
        v_cam_optic_cam_in_loop: Vxyz,
        vxyz_corners_in_loop: Vxyz,
        fit_surface_control_parameters: dict,
        u_pixel_pointing_cam: Uxyz,
        search_spiral: list[tuple[int, int, float]],
        loop_idx: int,
        loop_record_list: list[list[dict]],
    ) -> tuple[Vxyz, SpatialOrientation]:
        # Report loop status.
        lt.info(f'fit_surface_sf2gen3_loop_body(), loop_idx={loop_idx}...')

        # Fetch loop control information.
        loop_control_list = fit_surface_control_parameters["loop_control_list"]
        search_camera_pose_control_list = fit_surface_control_parameters["search_camera_pose_control_list"]

        # Prepare a record to store information about this pass through the loop.
        loop_record = {"loop_idx": loop_idx, "is_key": ("key" in loop_control_list[loop_idx]), "loop_action_list": []}

        # 1. Project facet boundary vertices along z onto surface equation COEFFS ==> 3-d facet vertices V'.
        z_corners_sfc = sf2.coef_to_points(vxyz_corners_in_loop, self.surface.surf_coefs, 2)
        vxyz_corners_sfc = copy.deepcopy(vxyz_corners_in_loop)
        vxyz_corners_sfc.data[2, :] = z_corners_sfc
        # Note how far the vertices moved.
        vxyz_corners_change = vxyz_corners_sfc - vxyz_corners_in_loop
        loop_record["vxyz_corners"] = vxyz_corners_sfc
        loop_record["vxyz_corner_change"] = vxyz_corners_change

        # 2. Use camera model and current POSE estimate to project 3-d vertices onto image.
        vxy_corners_sfc_reproj = camera.project(vxyz_corners_sfc, r_cam_optic_in_loop.inv(), v_cam_optic_cam_in_loop)

        # 3. Refine projected image points by snapping onto edges in mask image.
        sfc_pt_reproj_pt_snapped_pt_list = ip.snap_points_to_nearest_edge(
            vxyz_corners_sfc, vxy_corners_sfc_reproj, mask_processed, search_spiral
        )
        vxy_corners_sfc_reproj_matched = Vxy.from_list([a[1] for a in sfc_pt_reproj_pt_snapped_pt_list])
        vxy_corners_sfc_reproj_snap = Vxy.from_list([a[2] for a in sfc_pt_reproj_pt_snapped_pt_list])
        # Plot reprojected points over mask image
        if self.debug.diagnostic_level >= ssdo.DIAGNOSTIC_ALL:
            ssdo.reproj_snap_2(
                vxy_corners_sfc_reproj_matched, vxy_corners_sfc_reproj_snap, loop_idx=loop_idx, debug=self.debug
            )

        # 4. Perform detailed SOFAST pose analysis to refine mirror pose relative to SOFAST screen and camera.
        if "align_camera_to_image" in loop_control_list[loop_idx]:
            loop_record["loop_action_list"].append("find_best_camera_pose_preserving_aim_and_distance")
            r_cam_optic_new, v_cam_optic_cam_new, camera_view_alignment_rms_error, camera_view_dist_optic_screen = (
                find_best_camera_pose_preserving_aim_and_distance(
                    r_cam_optic_in_loop,
                    v_cam_optic_cam_in_loop,
                    orientation_before_fit_surface,
                    vxyz_corners_sfc,
                    facet_data.u_facet_centroid_normal,
                    self.v_align_point_optic,
                    self.dist_optic_screen,
                    mask_processed,
                    search_spiral,
                    search_camera_pose_control_list,
                    loop_idx,
                    loop_record_list,
                    self.debug,
                    loop_record,
                )
            )
            loop_record["pose_rms"] = camera_view_alignment_rms_error
            loop_record["pose_dist_optic_screen"] = camera_view_dist_optic_screen
            # Report the outcome of the pose search.
            # Since this is detailed information about the outcome of a main step, print for main-level diagnostics or above.
            if self.debug.diagnostic_level >= ssdo.DIAGNOSTIC_MAIN:
                lt.info(
                    f'In fit_surface_sf2gen3, final reproject-to-mask-edges alignment error={camera_view_alignment_rms_error}.'
                    f'In fit_surface_sf2gen3, final reproject-to-mask-edges dist_optic_screen={camera_view_dist_optic_screen}.'
                )
        else:
            r_cam_optic_new = r_cam_optic_in_loop
            v_cam_optic_cam_new = v_cam_optic_cam_in_loop

        # Update orientation and surface model to reflect new camera pose.
        # Determine whether to generate the diagnostic plot for this moment.
        draw_diagnostic_plot = False
        if self.debug.diagnostic_level >= ssdo.DIAGNOSTIC_ALL:
            # Then draw, because we're drawing everything.
            draw_diagnostic_plot = True
        if (
            (self.debug.diagnostic_level >= ssdo.DIAGNOSTIC_MAIN)
            or ((self.debug.diagnostic_level >= ssdo.DIAGNOSTIC_KEY) and loop_record["is_key"])
            or ((self.debug.diagnostic_level >= ssdo.DIAGNOSTIC_SUM) and (loop_idx == len(loop_control_list) - 1))
        ):
            # Then draw, unless we're about to align to average slope, in which case we will draw after that is completed.
            if "align_to_average_slope" not in loop_control_list[loop_idx]:
                draw_diagnostic_plot = True
        # Update to the new pose.
        u_avg_measured_normal, u_avg_fit_normal, ori_new = self.update_to_new_pose(
            r_cam_optic_new,
            v_cam_optic_cam_new,
            u_pixel_pointing_cam,
            orientation_before_fit_surface,
            vxyz_corners_sfc,
            loop_idx,
            loop_record,
            "_1",
            "After Align",
            draw_diagnostic_plot,
        )
        if self.debug.diagnostic_level > ssdo.DIAGNOSTIC_NONE:
            # Compute reprojected facet vertices, before following steps which might modify camera pose.
            # We compute these within a debug clause, because they are only consumed downstream by a debug
            # plot, which shows the before/after comparison.
            vxy_corners_sfc_reproj_new_A = camera.project(
                vxyz_corners_sfc, ori_new.r_cam_optic.inv(), ori_new.v_cam_optic_cam
            )
            if self.debug.diagnostic_level >= ssdo.DIAGNOSTIC_ALL:
                ssdo.reproj_after_snap_snap(
                    vxy_corners_sfc_reproj_snap, vxy_corners_sfc_reproj_new_A, loop_idx, self.debug
                )

        # 4b. Align based on average slope.
        if "align_to_average_slope" in loop_control_list[loop_idx]:
            loop_record["loop_action_list"].append("align_fit_and_measured_average_slopes")
            # Capture current camera rotation and translation.
            r_cam_optic_new_copy = copy.deepcopy(ori_new.r_cam_optic)
            v_cam_optic_cam_new_copy = copy.deepcopy(ori_new.v_cam_optic_cam)
            # Calculate the rotation needed to align the normal vectors
            r_align_step = u_avg_measured_normal.align_to(u_avg_fit_normal)
            loop_record["r_align_step"] = r_align_step
            # Update orientation.
            r_cam_optic_new_2 = r_align_step * r_cam_optic_new_copy
            v_cam_optic_cam_new_2 = v_cam_optic_cam_new_copy
            # Summarize the average slope alignment.  Since this is fine-detail information, only print for full diagnostics.
            if self.debug.diagnostic_level >= ssdo.DIAGNOSTIC_ALL:
                lt.info("\nIn fit_surface_sf2gen3(), Rotation aligning with average surface normal:")
                lt.info("   r_cam_optic_new_copy = " + str(r_cam_optic_new_copy.as_euler('XYZ', degrees=True)))
                lt.info("   r_align_step         = " + str(r_align_step.as_euler('XYZ', degrees=True)))
                lt.info("   r_cam_optic_new_2    = " + str(r_cam_optic_new_2.as_euler('XYZ', degrees=True)))
                lt.info("\n")

            # Update orientation and surface model to reflect new camera pose.
            # Determine whether to generate the diagnostic plot for this moment.
            draw_diagnostic_plot = False
            if self.debug.diagnostic_level >= ssdo.DIAGNOSTIC_ALL:
                # Then draw, because we're drawing everything.
                draw_diagnostic_plot = True
            if (
                (self.debug.diagnostic_level >= ssdo.DIAGNOSTIC_MAIN)
                or ((self.debug.diagnostic_level >= ssdo.DIAGNOSTIC_KEY) and loop_record["is_key"])
                or ((self.debug.diagnostic_level >= ssdo.DIAGNOSTIC_SUM) and (loop_idx == len(loop_control_list) - 1))
            ):
                # Then draw.
                draw_diagnostic_plot = True
            # Update to the new pose.
            u_avg_measured_normal_2, u_avg_fit_normal_2, ori_new_2 = self.update_to_new_pose(
                r_cam_optic_new_2,
                v_cam_optic_cam_new_2,
                u_pixel_pointing_cam,
                orientation_before_fit_surface,
                vxyz_corners_sfc,
                loop_idx,
                loop_record,
                "_2",
                "After Average Align",
                draw_diagnostic_plot,
            )
            # We clobber ori_new, since ori_new_2 has new content.
            ori_new = ori_new_2
        else:
            loop_record["r_align_step"] = None

        # 7. Using surface normals at points, compute regression fit for slope coefficients.
        # 8. Convert fit slope coefficients to new surface COEFFS' = c0', c1x', c2x2', c3y', c4xy', c5y2'.
        if "fit_slopes" in loop_control_list[loop_idx]:
            loop_record["loop_action_list"].append("fit_slopes")
            self.surface.fit_slopes()
        loop_record["surf_coefs"] = self.surface.surf_coefs
        loop_record["slope_coefs"] = self.surface.slope_coefs

        # Set the fine facet boundary z values to lie on the new fit surface.
        loop_record["loop_action_list"].append("facet corner z values to new surface")
        z_facet_corners_hires_4 = sf2.coef_to_points(vxyz_corners_sfc, self.surface.surf_coefs, 2)
        v_facet_corners_hires_4 = copy.deepcopy(vxyz_corners_sfc)
        v_facet_corners_hires_4.data[2, :] = z_facet_corners_hires_4
        # Check fine facet boundary z values.
        v_facet_corners_hires_4_minus_1 = v_facet_corners_hires_4 - vxyz_corners_sfc
        largest_change = abs(v_facet_corners_hires_4_minus_1.data[2, :]).max()
        # Summarize surface change.  Since this is fine-detail information, only print for full diagnostics.
        if self.debug.diagnostic_level >= ssdo.DIAGNOSTIC_ALL:
            lt.info(
                f"In fit_surface_sf2gen3(), maximum z difference between high-resolution corners before and after fit = {largest_change} m."
            )

        # Show high-resolution points reprojected (after snap to new fit surface).
        if self.debug.diagnostic_level > ssdo.DIAGNOSTIC_NONE:
            loop_record["loop_action_list"].append("project updated facet corners to image")
            # Plot reprojected points over mask image
            if (
                (self.debug.diagnostic_level >= ssdo.DIAGNOSTIC_MAIN)
                or ((self.debug.diagnostic_level >= ssdo.DIAGNOSTIC_KEY) and loop_record["is_key"])
                or ((self.debug.diagnostic_level >= ssdo.DIAGNOSTIC_SUM) and (loop_idx >= (len(loop_control_list) - 1)))
            ):
                ssdo.reproj_after_fit(
                    vxy_corners_sfc_reproj_snap,
                    vxy_corners_sfc_reproj_new_A,
                    v_facet_corners_hires_4,
                    ori_new,
                    loop_idx,
                    self.debug,
                )
            if self.debug.diagnostic_level >= ssdo.DIAGNOSTIC_ALL:
                ssdo.figure_intersection_surface_situation(
                    "After Slope Fit",
                    vxyz_corners_sfc,
                    v_facet_corners_hires_4,
                    self.surface,
                    ori_new,
                    loop_idx,
                    self.debug,
                )

        # Store the progress of this loop iteration.
        # We store this at the end of the loop, because it shows the result of the loop.
        # And there might be sub-loops iterating above.
        loop_record_list.append(loop_record)

        # Return.
        return vxyz_corners_sfc, ori_new

    def update_to_new_pose(
        self,
        r_cam_optic_new: Rotation,
        v_cam_optic_cam_new: Vxyz,
        u_pixel_pointing_cam: Uxyz,
        orientation_before_fit_surface: SpatialOrientation,
        vxyz_corners_sfc: Vxyz,
        loop_idx: int,
        loop_record: list[dict],
        loop_action_suffix: str,
        context: str,
        draw_diagnostic_plot: bool,
    ) -> tuple[Uxyz, Uxyz, SpatialOrientation]:
        # Ensure that the orientation reflects the current camera pose.
        loop_record["loop_action_list"].append("update_pose" + loop_action_suffix)
        ori_new = copy.deepcopy(orientation_before_fit_surface)
        ori_new.orient_optic_cam(r_cam_optic_new, v_cam_optic_cam_new)
        loop_record["r_cam_optic"] = ori_new.r_cam_optic
        loop_record["v_cam_optic_cam"] = ori_new.v_cam_optic_cam

        # The pixel pointing directions are rigidly connected to the camera.
        # So when the camera moves, these vectors change, when expressed in optic coordinates.
        u_active_pixel_pointing_optic_new = u_pixel_pointing_cam.rotate(ori_new.r_cam_optic)

        # The screen points are rigidly connected to the screen, which is rigidly connected
        # to the camera by an unchanging calibration transform.
        # So when the camera moves, the screen points move, when expressed in optic coordinates.
        v_screen_points_optic_new = ori_new.trans_screen_optic.apply(self.v_screen_points_screen)
        v_optic_cam_optic_new = ori_new.v_optic_cam_optic
        u_measure_pixel_pointing_optic_new = self.surface.u_measure_pixel_pointing_optic.rotate(ori_new.r_cam_optic)
        v_align_point_optic_new = self.v_align_point_optic  # Align point is defined in optic coords.
        v_optic_screen_optic_new = ori_new.v_optic_screen_optic

        # Update surface cache
        self.surface.u_active_pixel_pointing_optic = u_active_pixel_pointing_optic_new[:: self.surface.downsample]
        self.surface.v_screen_points_optic = v_screen_points_optic_new[:: self.surface.downsample]
        self.surface.v_optic_cam_optic = v_optic_cam_optic_new
        self.surface.u_measure_pixel_pointing_optic = u_measure_pixel_pointing_optic_new
        self.surface.v_align_point_optic = v_align_point_optic_new
        self.surface.v_optic_screen_optic = v_optic_screen_optic_new

        # 5. Using POSE' project rays from camera to COEFFS surface, finding intersection points INT.
        # Downsample measurement data
        u_active_pixel_pointing_optic_new_downsample = u_active_pixel_pointing_optic_new[:: self.surface.downsample]
        # Project camera pixel rays and intersect with fit surface
        loop_record["loop_action_list"].append("intersect_camera_rays_with_surface" + loop_action_suffix)
        self.surface.v_surf_int_pts_optic = self.surface.intersect(
            u_active_pixel_pointing_optic_new_downsample, ori_new.v_optic_cam_optic
        )
        loop_record["n_intersect"] = self.surface.v_surf_int_pts_optic.len()
        # Check for invalid points
        num_nans = np.isnan(self.surface.v_surf_int_pts_optic.data)
        if np.any(num_nans):
            warnings.warn(
                f"{num_nans.sum():d} / {num_nans.size:d} values are NANs in surface intersection points in iteration: ({loop_idx:d}).",
                stacklevel=2,
            )

        # Plot debug plot, before calculating slopes.
        # Since we will draw a plot after calculating slopes, only draw this plot if we are drawing everything.
        if self.debug.diagnostic_level >= ssdo.DIAGNOSTIC_ALL:
            ssdo.figure_intersection_surface_situation(
                # context.lower() + ", Intersect Rays",  # &&&& DELETE-SCAFFOLDING -- DELETE ONCE VERIFIED WORKS.
                context + ", Intersect Rays",
                vxyz_corners_sfc,
                None,
                self.surface,
                ori_new,
                loop_idx,
                self.debug,
            )

        # 6. Use intersection points and reflection points RF to compute surface normals at INT points.
        loop_record["loop_action_list"].append("calculate_slopes" + loop_action_suffix)
        self.surface.calculate_slopes()
        # Check for invalid points
        num_nans = np.isnan(self.surface.slopes)
        if np.any(num_nans):
            warnings.warn(
                f"{num_nans.sum():d} / {num_nans.size:d} values are NANs in slope data in iteration: ({loop_idx:d}).",
                stacklevel=2,
            )

        # Plot debug plot, after calculating slopes.
        if draw_diagnostic_plot:
            ssdo.figure_intersection_surface_situation(
                # context.lower() + ", Intersect, Calculate Slopes",  # &&&& DELETE-SCAFFOLDING -- DELETE ONCE VERIFIED WORKS.
                context + ", Intersect, Calculate Slopes",
                vxyz_corners_sfc,
                None,
                self.surface,
                ori_new,
                loop_idx,
                self.debug,
            )

        u_avg_fit_normal = self.surface.average_fit_normal()
        u_avg_measured_normal = self.surface.average_measured_normal()
        loop_record["u_avg_fit_normal"] = u_avg_fit_normal
        loop_record["u_avg_measured_normal"] = u_avg_measured_normal
        loop_record["u_avg_measured_minus_fit"] = u_avg_measured_normal.as_Vxyz() - u_avg_fit_normal.as_Vxyz()

        # Summarize slope analysis.  Since this is fine-detail information, only print for full diagnostics.
        if self.debug.diagnostic_level >= ssdo.DIAGNOSTIC_ALL:
            lt.info("\nIn fit_surface_sf2gen3(), " + context + ", Intersect Rays, Calculate Slopes:")
            lt.info("   normal_design_at_align_point = " + self.surface.normal_design_at_align_point().to_str())
            lt.info("   normal_fit_at_align_point    = " + self.surface.normal_fit_at_align_point().to_str())
            lt.info("   u_avg_fit_normal             = " + loop_record["u_avg_fit_normal"].to_str())
            lt.info("   u_avg_measured_normal        = " + loop_record["u_avg_measured_normal"].to_str())
            lt.info("   Delta: measured minus fit    = " + loop_record["u_avg_measured_minus_fit"].to_str())
            lt.info("\n")

        # Return the average surface normals.
        return u_avg_measured_normal, u_avg_fit_normal, ori_new
