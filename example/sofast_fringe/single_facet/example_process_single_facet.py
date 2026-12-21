"""
Module for processing and analyzing SOFAST data for a single facet mirror.

This script performs the following steps:

1. Load saved single facet SOFAST collection data from an HDF5 file.
2. Save projected sinusoidal fringe images to PNG format.
3. Save captured sinusoidal fringe images and mask images to PNG format.
4. Process data with SOFAST and save processed data to HDF5.
5. Generate a suite of plots and save image files.

Examples
--------
To run the script, simply execute it as a standalone program:

>>> python example_process_single_facet.py

This will perform the processing steps and save the results to the `data/output/single_facet` directory
with the following subfolders:

    B1_projected_fringes - The patterns sent to the display during the SOFAST measurement of the optic.
    B2_captured_fringes - The captured images of the displayed patterns as seen by the SOFAST camera.
    B3_diagnostics - Output reporting the progress of SOFAST.
    B4_analysis - The processed data from SOFAST.
    B5_plots - The output figure suite from a SOFAST characterization.

"""

import json
from os.path import join, basename, dirname, splitext

import argparse
import configparser

import imageio.v3 as imageio

import numpy as np

from scipy.spatial.transform import Rotation

from opencsp.app.sofast.lib.DisplayShape import DisplayShape as Display
from opencsp.app.sofast.lib.DefinitionFacet import DefinitionFacet
from opencsp.app.sofast.lib.Fringes import Fringes
from opencsp.app.sofast.lib.ImageCalibrationScaling import ImageCalibrationScaling
from opencsp.app.sofast.lib.MeasurementSofastFringe import MeasurementSofastFringe
from opencsp.app.sofast.lib.ProcessSofastFringe import ProcessSofastFringe as Sofast
import opencsp.app.sofast.lib.SofastConfiguration as sfcfg
import opencsp.app.sofast.lib.sofast_debug_figure_support as sdfs
from opencsp.app.sofast.lib.SpatialOrientation import SpatialOrientation
from opencsp.common.lib.camera.Camera import Camera
import opencsp.common.lib.deflectometry.SlopeSolver_diagnostic_output as ssdo
import opencsp.common.lib.csp.embedding_mirror_surface as ems
from opencsp.common.lib.csp.LightSourceSun import LightSourceSun
from opencsp.common.lib.csp.MirrorParametric import MirrorParametric, SYMMETRIC_PARABOLOID, ASTIGMATIC_PARABOLOID, PLANO
from opencsp.common.lib.csp.MirrorPoint import NEAREST_INTERPOLATION
from opencsp.common.lib.csp.StandardPlotOutput import StandardPlotOutput
from opencsp.common.lib.deflectometry.Surface2DParabolic import Surface2DParabolic
from opencsp.common.lib.deflectometry.Surface2DPlano import Surface2DPlano
from opencsp.common.lib.geometry.RegionXY import RegionXY
import opencsp.common.lib.geometry.TransformXYZ as txyz
from opencsp.common.lib.geometry.Uxyz import Uxyz
from opencsp.common.lib.geometry.Vxyz import Vxyz
from opencsp.common.lib.opencsp_path.opencsp_root_path import opencsp_code_dir
import opencsp.common.lib.render.view_spec as vs
import opencsp.common.lib.render_control.RenderControlFigure as rcfg
import opencsp.common.lib.render_control.RenderControlMirror as rcm
import opencsp.common.lib.render_control.RenderControlMirrorEmbedded as rcme
import opencsp.common.lib.render_control.RenderControlMirrorProjected as rcmp
import opencsp.common.lib.render_control.RenderControlPointSeq as rcps
import opencsp.common.lib.tool.file_tools as ft
import opencsp.common.lib.tool.log_tools as lt
import opencsp.common.lib.tool.string_tools as st


def process_single_facet(
    verbose: bool,
    # Input data
    file_camera: str,
    file_display: str,
    file_orientation: str,
    file_facet: str,
    file_calibration: str,
    file_measurement: str,
    # Output file control
    dir_save: str,
    measurement_id: str,
    post_process_id: str,
    # Analysis control
    fit_initial_focal_length_x: float,
    fit_initial_focal_length_y: float,
    fit_robust_least_squares: bool,
    fit_downsample: int,
    # Measured mirror surface
    measured_interpolation_type: str,
    # Reference mirror surface
    reference_mirror_surface_type: str,
    reference_mirror_focal_length_x: float,
    reference_mirror_focal_length_y: float,
    # Output rendering control
    output_fringe_images: bool,
    plots: StandardPlotOutput,
):
    """Performs processing of previously collected SOFAST data of single facet mirror.

    1. Load saved single facet SOFAST collection data from HDF5 file
    2. Save projected sinusoidal fringe images to PNG format
    3. Save captured sinusoidal fringe images and mask images to PNG format
    4. Processes data with SOFAST and save processed data to HDF5
    5. Generate plot suite and save image files
    """

    # General setup
    # =============

    # Set up save dir
    ft.create_directories_if_necessary(dir_save)

    # Construct output file prefix
    output_file_prefix = measurement_id + "_" + post_process_id + "_"

    # 1. Load saved single facet Sofast collection data
    # =================================================
    camera = Camera.load_from_hdf(file_camera)
    display = Display.load_from_hdf(file_display)
    orientation = SpatialOrientation.load_from_hdf(file_orientation)
    measurement = MeasurementSofastFringe.load_from_hdf(file_measurement)
    calibration = ImageCalibrationScaling.load_from_hdf(file_calibration)
    facet_data = DefinitionFacet.load_from_json(file_facet)

    if not output_fringe_images:
        lt.info("Fringe image output turned off; skipping output of projected and captured fringe images.")
    else:
        # 2. Save projected sinusoidal fringe images to PNG format
        # ========================================================
        fringes = Fringes(measurement.fringe_periods_x, measurement.fringe_periods_y)
        images = fringes.get_frames(
            640, 320, "uint8", [0, 255]
        )  # writes images we projected from sofast projector to disk
        dir_save_cur = join(dir_save, "B1_projected_fringes")
        ft.create_directories_if_necessary(dir_save_cur)
        # Save y images
        for idx_image in range(measurement.num_y_ims):
            image = images[..., idx_image]
            imageio.imwrite(join(dir_save_cur, output_file_prefix + f"y_{idx_image:02d}.png"), image)
        # Save x images
        for idx_image in range(measurement.num_x_ims):
            image = images[..., measurement.num_y_ims + idx_image]
            imageio.imwrite(join(dir_save_cur, output_file_prefix + f"x_{idx_image:02d}.png"), image)

        # 3. Save captured sinusoidal fringe images and mask images to PNG format
        # =======================================================================
        dir_save_cur = join(dir_save, "B2_captured_fringes")
        ft.create_directories_if_necessary(dir_save_cur)

        # Save mask (like a pixel mask value (all 0s, all 255s)) images
        for idx_image in [0, 1]:
            image = measurement.mask_images[..., idx_image]
            imageio.imwrite(
                join(dir_save_cur, output_file_prefix + f"mask_{idx_image:02d}.png"), image.astype(np.uint8)
            )
        # Save y images (when lines were vertical, e.g.)
        for idx_image in range(measurement.num_y_ims):
            image = measurement.fringe_images_y[..., idx_image]
            imageio.imwrite(join(dir_save_cur, output_file_prefix + f"y_{idx_image:02d}.png"), image.astype(np.uint8))
        # Save x images (when lines were horizontal, e.g.)
        for idx_image in range(measurement.num_x_ims):
            image = measurement.fringe_images_x[..., idx_image]
            imageio.imwrite(join(dir_save_cur, output_file_prefix + f"x_{idx_image:02d}.png"), image.astype(np.uint8))

    # 4. Review and check input
    # =========================
    # Diagnostic output directory
    dir_save_cur = join(dir_save, "B3_diagnostics")
    ft.create_directories_if_necessary(dir_save_cur)

    # Construct the expected mirror and initial fit surface
    # based on the input nominal optic definition.
    facet_vertices = facet_data.v_facet_corners.projXY()
    facet_region = RegionXY.from_vertices(facet_vertices)
    if reference_mirror_surface_type == SYMMETRIC_PARABOLOID:
        mirror_reference = MirrorParametric.generate_symmetric_paraboloid(reference_mirror_focal_length_x, facet_region)
        fit_surface = Surface2DParabolic(
            initial_focal_lengths_xy=(fit_initial_focal_length_x, fit_initial_focal_length_x),
            robust_least_squares=fit_robust_least_squares,
            downsample=fit_downsample,
        )
    elif reference_mirror_surface_type == ASTIGMATIC_PARABOLOID:
        mirror_reference = MirrorParametric.generate_astigmatic_xy_paraboloid(
            reference_mirror_focal_length_x, reference_mirror_focal_length_y, facet_region
        )
        fit_surface = Surface2DParabolic(
            initial_focal_lengths_xy=(fit_initial_focal_length_x, fit_initial_focal_length_y),
            robust_least_squares=fit_robust_least_squares,
            downsample=fit_downsample,
        )
    elif reference_mirror_surface_type == PLANO:
        mirror_reference = MirrorParametric.generate_flat(facet_region)
        fit_surface = Surface2DPlano(robust_least_squares=fit_robust_least_squares, downsample=fit_downsample)
    else:
        lt.error_and_raise(
            ValueError,
            f'Reference mirror surface type {reference_mirror_surface_type} is not one of ["{SYMMETRIC_PARABOLOID}," "{ASTIGMATIC_PARABOLOID}," or "{PLANO}"].',
        )
        mirror_reference = None  # Eliminate Pylint error message.  Never executes.
        fit_surface = None  # Eliminate Pylint error message.  Never executes.

    # &&&& DELETE-SCAFFOLDING -- ADD EXAGGERATED Z

    # &&&& DELETE-SCAFFOLDING -- FIXUP
    fit_surface_control_parameters = {
        # Maximum lateral distance to shift when searching for a camera pose that aligns with observed image.
        "search_spiral_max_radius": 50,
        # Commands controlling the main iterative loop searching for the mirror pose relative to the SOFAST apparatus.
        # These specify which computation(s) are performed for each step.
        "loop_control_list": [
            ["key"],  # loop_idx =  0
            ["align_camera_to_image", "key"],  # loop_idx =  1
            ["align_to_average_slope"],  # loop_idx =  2
            ["align_to_average_slope"],  # loop_idx =  3
            ["align_to_average_slope"],  # loop_idx =  4
            ["align_to_average_slope"],  # loop_idx =  5
            ["align_to_average_slope"],  # loop_idx =  6
            ["align_to_average_slope", "key"],  # loop_idx =  7
            ["fit_slopes"],  # loop_idx =  8
            ["fit_slopes"],  # loop_idx =  9
            ["fit_slopes", "key"],  # loop_idx = 10
            ["align_camera_to_image", "key"],  # loop_idx = 11
            ["fit_slopes"],  # loop_idx = 12
            ["fit_slopes"],  # loop_idx = 13
            ["fit_slopes"],  # loop_idx = 14
            ["fit_slopes"],  # loop_idx = 15
            ["fit_slopes"],  # loop_idx = 16
            ["fit_slopes"],  # loop_idx = 17
            ["fit_slopes"],  # loop_idx = 18
            ["fit_slopes"],  # loop_idx = 19
            ["fit_slopes", "key"],  # loop_idx = 20
        ],
        # Construct control parameters for subloop iteration to refine lateral camera position.
        "search_camera_pose_control_list": [
            {
                "r": 0.01,  # 0.002 # m
                "beta_step": np.radians(30.0),
                "dtheta_step": np.radians(1.0),
                "abs_max_delta_dtheta": np.radians(10.0),
            },
            {
                "r": 0.005,  # 0.002 # m
                "beta_step": np.radians(30.0),
                "dtheta_step": np.radians(0.5),
                "abs_max_delta_dtheta": np.radians(2.5),
            },
            {
                "r": 0.0025,  # 0.002 # m
                "beta_step": np.radians(30.0),
                "dtheta_step": np.radians(0.25),
                "abs_max_delta_dtheta": np.radians(1.25),
            },
            {
                "r": 0.001,  # 0.002 # m
                "beta_step": np.radians(30.0),
                "dtheta_step": np.radians(0.1),
                "abs_max_delta_dtheta": np.radians(0.5),
            },
        ],
    }
    # &&&& DELETE-SCAFFOLDING -- FIXUP

    # &&&& DELETE-SCAFFOLDING -- BEGIN SURFACE NORMAL NEEDLE STUDY
    needle_length = 0.5  # 0.1  # 0.5  # m  # &&&& DELETE-SCAFFOLDING -- INPUT FROM SETTINGS.INI FILE
    sofast_view_azim_deg = -21.40  # &&&& DELETE-SCAFFOLDING -- INPUT FROM SETTINGS.INI FILE
    sofast_view_elev_deg = 49.84  # &&&& DELETE-SCAFFOLDING -- INPUT FROM SETTINGS.INI FILE
    sofast_view_roll_deg = 74  # &&&& DELETE-SCAFFOLDING -- INPUT FROM SETTINGS.INI FILE
    pause_to_set_view_direction = False  # &&&& DELETE-SCAFFOLDING -- INPUT FROM COMMAND-LINE ARGUMENTS
    draw_exaggerated_z_views = False  # True  # &&&& DELETE-SCAFFOLDING -- INPUT FROM SETTINGS.INI FILE
    exaggerated_zlim = 0.02  # None  # &&&& DELETE-SCAFFOLDING -- INPUT FROM SETTINGS.INI FILE
    # &&&& DELETE-SCAFFOLDING -- END SURFACE NORMAL NEEDLE STUDY

    # Calibrate fringes - (aka sinosoidal image)
    measurement.calibrate_fringe_images(calibration)

    # &&&& DELETE-SCAFFOLDING -- ADD PLOT OF CALIBRATION
    # &&&& DELETE-SCAFFOLDING -- (BUT WHAT ABOUT CALIBRATION SCALING TYPE?)

    # 5. Process data with Sofast
    # =============================

    # Instantiate sofast object
    sofast = Sofast(measurement, orientation, camera, display)

    # Turn on debug mode
    # &&&& DELETE-SCAFFOLDING -- BEGIN PASS-THROUGH HACK 1
    # if verbose:
    if True:  # True  # &&&& DELETE-SCAFFOLDING -- TEMPORARY
        # World extent, for rendering.
        world_x_limits = (-1.0, 1.0)
        world_y_limits = (-1.0, 1.0)
        world_z_limits = (0.0, 2.0)
        world_box = (world_x_limits, world_y_limits, world_z_limits)
        # Screen pose in world.
        screen_rotation = Rotation.from_euler('ZX', [180.0, -90.0], degrees=True)
        screen_translation = Vxyz([0.0, 1.0, 1.0])
        trans_screen_world = txyz.TransformXYZ.from_R_V(R=screen_rotation, V=screen_translation)
        # Length of SOFAST setup features to draw.
        z_axis_fov_distance = 0.9  # m.  Camera field of view (FOV)
        mirror_needle_length = 0.5  # 0.1  # m.  Surface normal needles on mirror.
        axis_length = 0.1  # m.  Coordinate system axes (x=red, y=green, z=blue).
        # Fill data carriers.
        # &&&& DELETE-SCAFFOLDING -- SEE OTHER FIELDS GETTING SET IN process_singlefacet_geometry() -- FIXUP AND SIMPLIFY
        sofast.params.debug_geometry.debug_active = True  # False  # True  # &&&& DELETE-SCAFFOLDING -- TEMPORARY
        # Values are DIAGNOSTIC_NONE, DIAGNOSTIC_SUM, DIAGNOSTIC_KEY, DIAGNOSTIC_MAIN, and DIAGNOSTIC_ALL.
        sofast.params.debug_geometry.diagnostic_level = ssdo.DIAGNOSTIC_ALL  # NONE SUM KEY MAIN ALL
        sofast.params.debug_geometry.save_dir = dir_save_cur
        # sofast.params.debug_geometry.figure_idx = debug_figure_idx # &&&& DELETE-SCAFFOLDING -- REMOVE BECAUSE SET PROPERLY LATER
        sofast.params.debug_geometry.world_box = world_box  # Used only for diagnostic rendering.
        sofast.params.debug_geometry.trans_screen_world = trans_screen_world  # Used only for diagnostic rendering.
        sofast.params.debug_geometry.z_axis_fov_distance = z_axis_fov_distance  # Used only for diagnostic rendering.
        sofast.params.debug_geometry.mirror_needle_length = mirror_needle_length  # Used only for diagnostic rendering.
        sofast.params.debug_geometry.axis_length = axis_length  # Used only for diagnostic rendering.
        sofast.params.debug_geometry.display = display  # Used only for diagnostic rendering.
        sofast.params.debug_geometry.mirror = mirror_reference  # Used only for diagnostic rendering.
        sofast.params.debug_geometry.facet_data = facet_data  # Used only for diagnostic rendering.
        sofast.params.debug_geometry.draw_sofast_setup_axis_grid = True  # Used only for diagnostic rendering.
        sofast.params.debug_geometry.draw_sofast_setup_embedding_mirror = False  # Used only for diagnostic rendering.
        sofast.params.debug_geometry.draw_sofast_setup_mirror_projection = False  # Used only for diagnostic rendering.
        sofast.params.debug_slope_solver.debug_active = True  # False  # True  # &&&& DELETE-SCAFFOLDING -- TEMPORARY
        # Values are DIAGNOSTIC_NONE, DIAGNOSTIC_SUM, DIAGNOSTIC_KEY, DIAGNOSTIC_MAIN, and DIAGNOSTIC_ALL.
        sofast.params.debug_slope_solver.diagnostic_level = sofast.params.debug_geometry.diagnostic_level
        sofast.params.debug_slope_solver.save_dir = dir_save_cur
        sofast.params.debug_slope_solver.figure_idx = 100
        sofast.params.debug_slope_solver.figure_idx = 100
        sofast.params.debug_slope_solver.debug_geometry = (
            sofast.params.debug_geometry
        )  # Used only for diagnostic rendering.
    # &&&& DELETE-SCAFFOLDING -- END PASS-THROUGH HACK 1

    # Initialize debug figure counter.
    debug_figure_idx = 0

    # Draw reference mirror, to enable review of what is requested.
    if sofast.params.debug_geometry.diagnostic_level >= ssdo.DIAGNOSTIC_SUM:
        debug_figure_idx = draw_and_save_views_of_reference_mirror(
            mirror_reference=mirror_reference,
            facet_data=facet_data,
            needle_length=needle_length,
            sofast_view_azim_deg=sofast_view_azim_deg,
            sofast_view_elev_deg=sofast_view_elev_deg,
            sofast_view_roll_deg=sofast_view_roll_deg,
            pause_to_set_view_direction=pause_to_set_view_direction,
            draw_exaggerated_z_views=draw_exaggerated_z_views,
            exaggerated_zlim=exaggerated_zlim,
            dir_save_cur=dir_save_cur,
            debug_figure_idx=debug_figure_idx,
        )

    # Set the figure index for subsequenct diagnostic figures.
    sofast.params.debug_geometry.figure_idx = debug_figure_idx

    # Draw SOFAST setup, wthout a mirror.
    if sofast.params.debug_geometry.diagnostic_level >= ssdo.DIAGNOSTIC_MAIN:
        # 3-d
        figure_title = "SOFAST Setup, Without Mirror, Before Process"
        fig_rec = sdfs.start_debug_3d_figure(figure_title, view_spec=vs.view_spec_3d())
        # Version: SofastConfiguration class object.
        config_for_plots = sfcfg.SofastConfiguration()
        config_for_plots.load_sofast_object(sofast)
        # Provide different display data depending on fringe or fixed.
        config_for_plots.visualize_setup(
            fig_rec.view,
            title=None,
            length_z_axis_cam=0.25,
            axis_length=0.0625,
            min_axis_length_screen=0.03125,
            v_screen_object_screen=None,
            r_object_screen=None,
        )
        fig_rec.view.show()
        sdfs.finish_debug_3d_figure(figure_title, 'geometry', fig_rec, sofast.params.debug_geometry)

    # Process SOFAST
    # &&&& DELETE-SCAFFOLDING -- BEGIN PASS-THROUGH HACK 2
    try:
        # Process
        # # &&&& DELETE-SCAFFOLDING -- GEN 2 VERSION:  sofast.process_optic_singlefacet(facet_data, fit_surface)
        sofast.process_optic_singlefacet_sf2gen3(facet_data, fit_surface, fit_surface_control_parameters)
        # Get measurement statistics
        config = sfcfg.SofastConfiguration()
        config.load_sofast_object(sofast)
        measurement_stats = config.get_measurement_stats()
    except ValueError as e:
        lt.error(f'A processing error occurred: {e}')
        # Save all debug figures
        save_all_debug_figures(dir_save_cur, sofast)
        return
    # # &&&& DELETE-SCAFFOLDING -- MIDDLE PASS-THROUGH HACK 2
    # # Process
    # # # &&&& DELETE-SCAFFOLDING -- GEN 2 VERSION: sofast.process_optic_singlefacet(facet_data, fit_surface)
    # sofast.process_optic_singlefacet_sf2gen3(facet_data, fit_surface)
    # # Get measurement statistics
    # config = SofastConfiguration()
    # config.load_sofast_object(sofast)
    # measurement_stats = config.get_measurement_stats()
    # # &&&& DELETE-SCAFFOLDING -- END PASS-THROUGH HACK 2

    # Save all debug figures
    save_all_debug_figures(dir_save_cur, sofast)

    # 6. Save processed data to HDF5
    # =============================================================
    dir_save_cur = join(dir_save, "B4_analysis")
    ft.create_directories_if_necessary(dir_save_cur)

    # Save processed data to HDF5 format
    sofast.save_to_hdf(join(dir_save_cur, output_file_prefix + "data_sofast_processed.h5"))

    # Save measurement stats as JSON
    with open(join(dir_save_cur, output_file_prefix + "measurement_statistics.json"), "w", encoding="utf-8") as f:
        json.dump(measurement_stats, f, indent=3)

    # 7. Generate plot suite and save images files
    # ============================================
    dir_save_cur = join(dir_save, "B5_plots")
    ft.create_directories_if_necessary(dir_save_cur)

    # Get measured and reference optics
    # Measured mirror
    mirror_measured = sofast.get_optic(measured_interpolation_type).mirror.no_parent_copy()
    # Reference mirror
    if reference_mirror_surface_type == SYMMETRIC_PARABOLOID:
        mirror_reference = MirrorParametric.generate_symmetric_paraboloid(
            reference_mirror_focal_length_x, mirror_measured.region
        )
    elif reference_mirror_surface_type == ASTIGMATIC_PARABOLOID:
        mirror_reference = MirrorParametric.generate_astigmatic_xy_paraboloid(
            reference_mirror_focal_length_x, reference_mirror_focal_length_y, mirror_measured.region
        )
    elif reference_mirror_surface_type == PLANO:
        mirror_reference = MirrorParametric.generate_flat(mirror_measured.region)
    else:
        lt.error_and_raise(
            ValueError,
            f'Reference mirror surface type {reference_mirror_surface_type} is not one of ["{SYMMETRIC_PARABOLOID}," "{ASTIGMATIC_PARABOLOID}," or "{PLANO}"].',
        )
        mirror_reference = None  # Eliminate Pylint error message.  Never executes.

    # Save optic objects and output destination
    plots.optic_measured = mirror_measured
    plots.optic_reference = mirror_reference
    plots.options_file_output.output_dir = dir_save_cur
    plots.options_file_output.file_prefix = output_file_prefix

    # Create standard output plots
    plots.plot()


def draw_and_save_views_of_reference_mirror(
    mirror_reference: MirrorParametric,
    facet_data: DefinitionFacet,
    needle_length: float,
    sofast_view_azim_deg: float,
    sofast_view_elev_deg: float,
    sofast_view_roll_deg: float,
    pause_to_set_view_direction: bool,
    draw_exaggerated_z_views: bool,
    exaggerated_zlim: float | None,
    dir_save_cur: str,
    debug_figure_idx: int,
) -> int:
    """
    Draw plots of reference mirror from multiple viewpoints,
    to enable review of what is requested.
    """
    # Initialization.
    fig_control = rcfg.RenderControlFigure(tile=False)
    mirror_style = rcm.RenderControlMirror()
    embedding_style = rcme.RenderControlMirrorEmbedded(margin=0.01, round_to=0.25)

    # Standard views: 3d, xy, xz, yz
    view_spec_list = [vs.view_spec_3d(), vs.view_spec_xy(), vs.view_spec_xz(), vs.view_spec_yz()]
    for view_spec in view_spec_list:
        # Draw the expected mirror and its embedding surface.
        fig_record = ems.setup_and_draw_mirror_and_embedding_mirror(
            figure_control=fig_control,
            parametric_mirror=mirror_reference,
            title='Expected Mirror',
            view_spec=view_spec,
            mirror_style=mirror_style,
            embedding_style=embedding_style,
        )
        # Draw the expected mirror centroid defined by the facet definition file.
        draw_centroid_and_centroid_normal(fig_record, facet_data, needle_length)
        # Save.
        save_reference_mirror_figure(fig_record, dir_save_cur, debug_figure_idx)
        debug_figure_idx += 1

    # 3d view, from SOFAST look direction.
    # Draw the expected mirror and its embedding surface.
    fig_record = ems.setup_and_draw_mirror_and_embedding_mirror(
        figure_control=fig_control,
        parametric_mirror=mirror_reference,
        title='Expected Mirror, SOFAST View',
        view_spec=vs.view_spec_3d(),
        mirror_style=mirror_style,
        projected_style=rcmp.mirror_boundary(projected_color='lightgray'),
        embedding_style=embedding_style,
    )
    # Draw the expected mirror centroid defined by the facet definition file.
    draw_centroid_and_centroid_normal(fig_record, facet_data, needle_length)
    # We are now drawing the second instance of a 3-d plot, so we will change the view
    # direction to see the view specified in the settings.ini file.  This is intended
    # to show roughly how the mirror is expected appear in a SOFAST camera image.
    lt.info(
        'In draw_and_save_reference_mirror(), setting view (azimuth, elevation, roll) to '
        + str((sofast_view_azim_deg, sofast_view_elev_deg, sofast_view_roll_deg))
        + ' degrees.'
    )
    fig_record.view.axis.view_init(azim=sofast_view_azim_deg, elev=sofast_view_elev_deg, roll=sofast_view_roll_deg)
    if pause_to_set_view_direction:
        # If the user has indicated, provide a user interaction window to rotate the plot until
        # the desired view direction is achieved.  Then after pressing "Enter" the resulting
        # view azimuth, elevation, and roll parameters are printed to the console.
        # These can then be entered in the settings.ini file to set the view direction for
        # the "SOFAST view" plot.
        # Note that I don't see a way to interactively adjust the roll parameter, so the user
        # will need to hypothesize a roll parameter, modify it in the settings.ini file, and
        # then run again to see the result.  They can then repeat this until the desired
        # view orientation is achieved.
        lt.info('')
        lt.info('Current view orientation:')
        lt.info('   azimuth   = ' + str(fig_record.view.axis.azim) + ' deg.')
        lt.info('   elevation = ' + str(fig_record.view.axis.elev) + ' deg.')
        lt.info('   roll      = ' + str(fig_record.view.axis.roll) + ' deg.')
        lt.info('In the 3-d plot window, manually rotate the view to the orientation that')
        lt.info('the SOFAST camera is expected to see.  For most installations, this is')
        lt.info('approximately where the surface normal at the facet origin is pointing')
        lt.info('directly at the camera.  In this orientation, the surface normal needle')
        lt.info('vanishes to zero apparent length.')
        lt.info('')
        input('Do not close the figure window.  Press "Enter" when ready.')
        lt.info('')
        lt.info('View direction when you pressed Enter:')
        lt.info('   Selected azimuth   = ' + str(fig_record.view.axis.azim) + ' deg.')
        lt.info('   Selected elevation = ' + str(fig_record.view.axis.elev) + ' deg.')
        lt.info('   Selected roll      = ' + str(fig_record.view.axis.roll) + ' deg.')
        lt.info('')
        lt.info('If you want this view to be used in the future, then enter the above')
        lt.info('values into the settings.ini file, and run the program again.')
        lt.info('')
    # Save.
    save_reference_mirror_figure(fig_record, dir_save_cur, debug_figure_idx)
    debug_figure_idx += 1

    # Standard views, but with exaggerated z: 3d, xy, xz, yz
    if draw_exaggerated_z_views:
        view_spec_list = [vs.view_spec_3d(), vs.view_spec_xy(), vs.view_spec_xz(), vs.view_spec_yz()]
        for view_spec in view_spec_list:
            # Draw the expected mirror and its embedding surface.
            fig_record = ems.setup_and_draw_mirror_and_embedding_mirror(
                figure_control=fig_control,
                parametric_mirror=mirror_reference,
                title='Expected Mirror, Exaggerated Z',
                view_spec=view_spec,
                exaggerate_z=True,
                exaggerated_zlim=exaggerated_zlim,
                mirror_style=mirror_style,
                embedding_style=embedding_style,
            )
            # Draw the expected mirror centroid defined by the facet definition file.
            draw_centroid_and_centroid_normal(fig_record, facet_data, needle_length)
            # Save.
            save_reference_mirror_figure(fig_record, dir_save_cur, debug_figure_idx)
            debug_figure_idx += 1

    # Return.
    return debug_figure_idx


def draw_centroid_and_centroid_normal(
    fig_record: rcfg.RenderControlFigure, facet_data: DefinitionFacet, needle_length: float
) -> None:
    """Draws the facet centroid and a needle from it showing the surface normal."""
    # Draw the expected mirror centroid defined by the facet definition file.
    facet_data.v_facet_centroid.draw_points(figure=fig_record, style=rcps.marker())
    # Surface normal at facet origin
    needle_base = facet_data.v_facet_centroid
    needle_tip = needle_base + (facet_data.u_facet_centroid_normal.as_Vxyz() * needle_length)
    needle = Vxyz.from_list((needle_base, needle_tip))
    needle.draw_line(figure=fig_record, style=rcps.outline(color='m'))


def save_reference_mirror_figure(
    fig_record: rcfg.RenderControlFigure, dir_save_cur: str, debug_figure_idx: int
) -> None:
    figure_file_body = fig_record.title.replace(',', '')
    figure_file_body = figure_file_body.replace(' ', '_')
    figure_dir_body_ext = join(dir_save_cur, f'{debug_figure_idx:02d}_input_{figure_file_body}')
    debug_figure_idx += 1
    fig_record.save(
        output_dir=dir_save_cur,
        output_file_body=figure_dir_body_ext,
        dpi=200,
        format='png',
        close_after_save=True,
        include_view_suffix=True,
        include_limit_suffix=False,
    )


def save_all_debug_figures(dir_save_cur: str, sofast: Sofast) -> None:
    """Saves the list of debug figures, so they can be studied later."""
    lt.info(f'Saving all debug figures to {dir_save_cur}.')
    for idx, fig in enumerate(sofast.params.debug_geometry.figures):
        debug_geometry_figure_dir_body_ext = join(dir_save_cur, f'debug_geometry_{idx:02d}.png')
        print("In process_single_facet(), saving debug_geometry figure:", debug_geometry_figure_dir_body_ext)
        fig.savefig(debug_geometry_figure_dir_body_ext)
    for idx_2, fig in enumerate(sofast.params.debug_slope_solver.slope_solver_figures):
        debug_slope_solver_figure_dir_body_ext = join(dir_save_cur, f'debug_slope_solver_{idx_2:02d}.png')
        print("In process_single_facet(), saving debug_slope_solver figure:", debug_slope_solver_figure_dir_body_ext)
        fig.savefig(debug_slope_solver_figure_dir_body_ext)


def example_process_single_facet_driver(arg_settings_dir_body_ext: str = None, verbose_param=None):
    """
    Sets up and runs the example_process_single_facet() routine.

    Parameters
    ----------

    arg_settings_dir_body_ext : str
        Full path and filename for settings file, containing input and output directories, plot control settings, etc.
        Optional.  If not provided, internal defaults are used.
        See code for options sought within file.

    verbose : bool
        If true, output detailed progress and calculation output.
    """
    # Setup plot control, which might have some values set from settings, if provided.
    plots = StandardPlotOutput()

    # Get settings
    # &&&& DELETE-SCAFFOLDING -- BEGIN PASS-THROUGH HACK 3
    # if arg_settings_dir_body_ext is None:
    if False:
        # &&&& DELETE-SCAFFOLDING -- END PASS-THROUGH HACK 3
        print("Using default control settings.")
        # Verbose control
        if verbose_param is None:
            verbose = False
        else:
            verbose = verbose_param
        # Define sample data directories
        dir_data_sofast = join(opencsp_code_dir(), "test/data/sofast_fringe")
        dir_data_common = join(opencsp_code_dir(), "test/data/sofast_common")
        # Input files
        file_camera = join(dir_data_common, "camera_sofast_downsampled.h5")
        file_display = join(dir_data_common, "display_distorted_2d.h5")
        file_orientation = join(dir_data_common, "spatial_orientation.h5")
        file_facet = join(dir_data_common, "Facet_NSTTF.json")
        file_calibration = join(dir_data_sofast, "data_measurement/image_calibration.h5")
        file_measurement = join(dir_data_sofast, "data_measurement/measurement_facet.h5")
        # Define save dir
        dir_save = join(dirname(__file__), "../data/output/single_facet")
        # Strings denoting computation.
        measurement_id = "Time_Mirror_InstrumentMode"
        post_process_id = "PostSpec"
        # Reference mirror surface
        reference_mirror_surface_type = SYMMETRIC_PARABOLOID  # Strings from MirrorParametric.py: SYMMETRIC_PARABOLOID, ASTIGMATIC_PARABOLOID, or PLANO
        reference_mirror_focal_length_x = 100.0  # Ignored if plano
        reference_mirror_focal_length_y = 100.0  # Ignored if plano or symmetric paraboloid
        # Analysis control
        initial_fit_factor = 2.0  # Dimensionless
        fit_initial_focal_length_x = reference_mirror_focal_length_x * initial_fit_factor  # 300.0
        fit_initial_focal_length_y = reference_mirror_focal_length_y * initial_fit_factor  # 300.0
        fit_robust_least_squares = True
        fit_downsample = 10
        # Measured mirror surface
        measured_interpolation_type = NEAREST_INTERPOLATION  # Strings from MirrorPoint.py: GIVEN_INTERPOLATION, BILINEAR_INTERPOLATION, CLOUGH_TOCHER_INTERPOLATION, or NEAREST_INTERPOLATION

        # Output rendering control
        output_fringe_images = True
        # Set plot control parameters to the values we want for the default example.
        plots.options_slope_vis.clim = 7
        plots.options_slope_vis.resolution = 0.001
        plots.options_slope_deviation_vis.clim = 1.5
        plots.options_slope_deviation_vis.resolution = 0.001
        plots.options_curvature_vis.resolution = 0.001
        plots.options_ray_trace_vis.enclosed_energy_max_semi_width = 1
        plots.options_file_output.to_save = True
        plots.options_file_output.number_in_name = False
        # Define viewing/illumination geometry
        v_target_center = Vxyz((0, 0, 100))
        v_target_normal = Vxyz((0, 0, -1))
        source = LightSourceSun.from_given_sun_position(Uxyz((0, 0, -1)), resolution=40)
        # Define ray trace parameters
        plots.params_ray_trace.source = source
        plots.params_ray_trace.v_target_center = v_target_center
        plots.params_ray_trace.v_target_normal = v_target_normal

    else:
        # &&&& DELETE-SCAFFOLDING -- BEGIN PASS-THROUGH HACK 4
        # arg_settings_dir_body_ext = r"C:\ctemp\OpenCSP_example_data\sofast_fringe\single_facet\input\Results\OLSL\20250818_163443\20250818_163443_SNLTF-A_OLSLrsqw_p001_default_process_single_facet_settings_ctemp.ini"
        arg_settings_dir_body_ext = r"Z:\input\Results\PASL\20250818_090647\20250818_090647_PAQ24-001_PASLr_p001_default_process_single_facet_settings.ini"
        # &&&& DELETE-SCAFFOLDING -- END PASS-THROUGH HACK 4
        print("Loading control from settings file:", arg_settings_dir_body_ext)
        if not ft.file_exists(arg_settings_dir_body_ext):
            print("ERROR: In " + basename(__file__) + ", settings file does not exist. Settings file:")
            print("   ", arg_settings_dir_body_ext)
            assert False
        settings = configparser.ConfigParser()
        settings.read(arg_settings_dir_body_ext)
        # Verbose control
        verbose_setting = settings["Default"]["verbose"]
        if verbose_param is None:
            verbose = verbose_setting
        else:
            verbose = verbose_param
        # Strings denoting computation
        measurement_id = st.verify_contiguous(settings["Default"]["measurement_id"])
        post_process_id = st.verify_contiguous(settings["Default"]["post_process_id"])
        # Input files
        file_camera = settings["Default"]["file_camera"]
        file_display = settings["Default"]["file_display"]
        file_orientation = settings["Default"]["file_orientation"]
        file_facet = settings["Default"]["file_facet"]
        file_calibration = settings["Default"]["file_calibration"]
        file_measurement = settings["Default"]["file_measurement"]
        # Define save dir
        dir_save_root = settings["Default"]["dir_save_root"]
        dir_save = dir_save_root + '_' + post_process_id
        # Analysis control
        fit_initial_focal_length_x = float(settings["Default"]["fit_initial_focal_length_x"])
        fit_initial_focal_length_y = float(settings["Default"]["fit_initial_focal_length_y"])
        fit_robust_least_squares = st.convert_true_false_string_to_boolean(
            settings["Default"]["fit_robust_least_squares"]
        )
        fit_downsample = int(settings["Default"]["fit_downsample"])
        # Measured mirror surface
        measured_interpolation_type = str(settings["Default"]["measured_interpolation_type"])
        # Reference mirror surface
        reference_mirror_surface_type = str(settings["Default"]["reference_mirror_surface_type"])
        if reference_mirror_surface_type == PLANO:
            reference_mirror_focal_length_x = None
            reference_mirror_focal_length_y = None
        else:
            reference_mirror_focal_length_x = st.float_or_none(settings["Default"]["reference_mirror_focal_length_x"])
            reference_mirror_focal_length_y = st.float_or_none(settings["Default"]["reference_mirror_focal_length_y"])
        # Output rendering control
        if "output_fringe_images" in settings["Default"]:
            output_fringe_images = st.convert_true_false_string_to_boolean(settings["Default"]["output_fringe_images"])
        else:
            output_fringe_images = True
        # Set plot control parameters
        plots.set_plot_control_from_settings(settings)

    # Ensure output directory is ready
    ft.create_directories_if_necessary(dir_save)

    # Set up logger
    logfile_dir_body_ext = join(
        dir_save, measurement_id + "_" + post_process_id + "_" + splitext(basename(__file__))[0] + '_log.txt'
    )
    print("logfile_dir_body_ext = ", logfile_dir_body_ext)
    lt.logger(logfile_dir_body_ext, lt.log.INFO)
    # Output standard lines
    if verbose:
        lt.info_strings_from_file(join(dirname(__file__), splitext(basename(__file__))[0] + '_README.md'))
        lt.info('Starting program ' + __file__)
        lt.info('verbose = ' + str(verbose))
        lt.info('file_camera = ' + str(file_camera))
        lt.info('file_display = ' + str(file_display))
        lt.info('file_orientation = ' + str(file_orientation))
        lt.info('file_facet = ' + str(file_facet))
        lt.info('file_calibration = ' + str(file_calibration))
        lt.info('file_measurement = ' + str(file_measurement))
        lt.info('dir_save = ' + str(dir_save))
        lt.info('measurement_id = ' + str(measurement_id))
        lt.info('post_process_id = ' + str(post_process_id))
        lt.info('dir_save = ' + str(dir_save))
        lt.info('measurement_id = ' + str(measurement_id))
        lt.info('post_process_id = ' + str(post_process_id))
        lt.info('fit_initial_focal_length_x = ' + str(fit_initial_focal_length_x))
        lt.info('fit_initial_focal_length_y = ' + str(fit_initial_focal_length_y))
        lt.info('fit_robust_least_squares = ' + str(fit_robust_least_squares))
        lt.info('fit_downsample = ' + str(fit_downsample))
        lt.info('measured_interpolation_type = ' + str(measured_interpolation_type))
        lt.info('reference_mirror_surface_type = ' + str(reference_mirror_surface_type))
        lt.info('reference_mirror_focal_length_x = ' + str(reference_mirror_focal_length_x))
        lt.info('reference_mirror_focal_length_y = ' + str(reference_mirror_focal_length_y))
        lt.info('output_fringe_images = ' + str(output_fringe_images))
    if verbose:
        lt.info('Calling routine example_process_single_facet(...)...')

    # Process and output
    process_single_facet(
        verbose,
        # Input data
        file_camera,
        file_display,
        file_orientation,
        file_facet,
        file_calibration,
        file_measurement,
        # Output file control
        dir_save,
        measurement_id,
        post_process_id,
        # Analysis control
        fit_initial_focal_length_x,
        fit_initial_focal_length_y,
        fit_robust_least_squares,
        fit_downsample,
        # Measured mirror surface
        measured_interpolation_type,
        # Reference mirror surface
        reference_mirror_surface_type,
        reference_mirror_focal_length_x,
        reference_mirror_focal_length_y,
        # Output rendering control
        output_fringe_images,
        plots,
    )


if __name__ == "__main__":
    # Parse command-line arguments, if any.
    # Execute "python <this_file>.py --help" to see usage tips.
    #
    # Source - https://stackoverflow.com/a
    # Posted by Martijn Pieters, modified by community. See post 'Timeline' for change history
    # Retrieved 2025-12-04, License - CC BY-SA 4.0
    parser = argparse.ArgumentParser(
        prog=__file__.rstrip(".py"),
        description='Analyze SOFAST measurement of a single facet, image processing, fitting, and producing analysis plots.  See "example_process_single_facet_README.md" for details.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "-s",
        "--settings_dir_body_ext",
        required=False,
        dest="settings_dir_body_ext",
        default=None,
        help="Settings file defining run parameters (input/output directories, etc).",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        dest="verbose",
        help="Output detailed information reporting run progress and calculations.",
    )
    args = parser.parse_args()
    arg_settings_dir_body_ext_main: str = args.settings_dir_body_ext
    verbose_main: bool = args.verbose

    # Manual override for use when debugging.  Comment this line for normal runs.
    # verbose: bool = True

    # Call driver.
    example_process_single_facet_driver(arg_settings_dir_body_ext_main, verbose_main)
