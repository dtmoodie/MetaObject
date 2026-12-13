metaobject_declare_module(NAME runtime_reflection
    DEPENDS
        metaobject_core
        metaobject_types
)

if(BUILD_TESTS)
    file(GLOB src "tests/*.cpp" "tests/*.hpp")
    add_executable(test_mo_runtime_reflection ${src})
    # metaobject_params: runtime_reflection.hpp pulls in params headers
    # (visitor_traits/memory.hpp -> MetaObject/params/IDataContainer.hpp), but
    # the module itself only declares core/types deps (params depends on
    # runtime_reflection, so the module can't).
    target_link_libraries(test_mo_runtime_reflection metaobject_runtime_reflection metaobject_params gtest gtest_main)
    set_target_properties(test_mo_runtime_reflection PROPERTIES FOLDER Tests/MetaObject/runtime_reflection)

    if(OpenCV_FOUND)
        target_compile_definitions(test_mo_runtime_reflection
            PRIVATE MO_HAVE_OPENCV
        )
        target_link_libraries(test_mo_runtime_reflection ${OpenCV_LIBRARIES})
    endif()
    add_test(NAME test_mo_runtime_reflection COMMAND test_mo_runtime_reflection)
    setup_msvc_target(test_mo_runtime_reflection)
endif()
