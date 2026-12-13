find_package(cereal QUIET)

if(NOT TARGET cereal)
    set(JUST_INSTALL_CEREAL ON CACHE BOOL "" FORCE)
    # v1.3.x gates install rules on CEREAL_INSTALL, which defaults to OFF for
    # subdirectory builds; the metaobject_* install(EXPORT) sets require the
    # cereal target to belong to an export set.
    set(CEREAL_INSTALL ON CACHE BOOL "" FORCE)
    add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/dependencies/cereal")
    set(cereal_INCLUDE_DIRS "${CMAKE_CURRENT_SOURCE_DIR}/dependencies/cereal/include" CACHE PATH "")
endif()
