set(VCPKG_TARGET_ARCHITECTURE x64)
set(VCPKG_CRT_LINKAGE dynamic)
set(VCPKG_LIBRARY_LINKAGE static)
set(VCPKG_PLATFORM_TOOLSET "v143")
set(VCPKG_DEP_INFO_OVERRIDE_VARS "v143")
# MSVC 14.40+ emits a constexpr std::mutex that crashes in the older msvcp140.dll
# bundled with Nuke 17.0 (14.36): the plugin fails with "DLL initialization routine failed".
set(VCPKG_C_FLAGS "")
set(VCPKG_CXX_FLAGS "/D_DISABLE_CONSTEXPR_MUTEX_CONSTRUCTOR")
