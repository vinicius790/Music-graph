"""Subpacote de visualizacoes PNG, SVG, GIF89a, Ciencia da Cor Oklab/SSIM e WebGPU Studio v2.0."""

from music_graph.viz.advanced_plots import (
    render_cqt_and_synchrosqueezed_png,
    render_psychoacoustics_and_va_dashboard,
    render_tonal_geometry_artifacts,
)
from music_graph.viz.color_science import (
    blend_srgb_gamma_correct,
    compute_rgb_ssim,
    delta_e_oklab,
    oklab_to_srgb,
    rgb_to_ycbcr_bt709,
    srgb_to_oklab,
    ycbcr_to_rgb_bt709,
)
from music_graph.viz.desmos_style import (
    render_desmos_animation,
    render_desmos_frame,
    render_desmos_storyboard,
)
from music_graph.viz.interactive_html import generate_interactive_studio_html
from music_graph.viz.oscilloscope import render_oscilloscope
from music_graph.viz.spectrogram import render_spectrogram_magma
from music_graph.viz.stereo_dashboard import render_stereo_dashboard
from music_graph.viz.svg_pro import (
    generate_timeline_video_html,
    render_analysis_report_artifacts,
    render_desmos_svg,
)
from music_graph.viz.wave_surface_3d import render_wave_surface_3d
from music_graph.viz.webgpu_studio import generate_webgpu_worklet_studio_html
