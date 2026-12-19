# Comfy Kitchen HIP dense INT8 attention

Unmodified kernel sources from [Comfy Kitchen v0.2.44](https://github.com/Comfy-Org/comfy-kitchen/tree/ab8e3cb3656344814806ef58622389ffbe0dbedf/comfy_kitchen/backends/hip),
distributed under Apache-2.0. `architecture_config.h` supplies the architecture
defines for the RiverFlash HIP build. RiverFlash calls the HIP launchers
directly; the Python and DLPack bindings are not needed.
