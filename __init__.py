"""BYOMocap — Dual-Mode Entrypoint for ComfyUI Custom Node Discovery.

Cloning this repository directly into `ComfyUI/custom_nodes/BYOMocap` exposes all
BYOMocap nodes automatically while keeping standalone CLI scripts unaffected.
"""
if __package__:
    from .comfyui_nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS, __version__
else:
    from comfyui_nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS, __version__

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "__version__"]
