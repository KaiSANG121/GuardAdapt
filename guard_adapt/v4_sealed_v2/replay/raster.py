"""Pin the EGL implementation and a single llvmpipe raster thread for exact RGB readbacks."""
import os
from pathlib import Path

SETTINGS = {
    "__EGL_VENDOR_LIBRARY_FILENAMES": "/usr/share/glvnd/egl_vendor.d/50_mesa.json",
    "LIBGL_ALWAYS_SOFTWARE": "1",
    "GALLIUM_DRIVER": "llvmpipe",
    "LP_NUM_THREADS": "1",
    "EGL_PLATFORM": "surfaceless",
    "MESA_SHADER_CACHE_DISABLE": "true",
}

def configure():
    assert Path(SETTINGS["__EGL_VENDOR_LIBRARY_FILENAMES"]).is_file()
    os.environ.update(SETTINGS)


def install():
    from robosuite.renderers.context import egl_context
    egl=egl_context.EGL

    def software_display(device_id=0):
        display=egl.eglGetDisplay(egl.EGL_DEFAULT_DISPLAY)
        assert display!=egl.EGL_NO_DISPLAY and egl.eglInitialize(display,None,None)==egl.EGL_TRUE
        return display

    egl_context.create_initialized_egl_device_display=software_display
