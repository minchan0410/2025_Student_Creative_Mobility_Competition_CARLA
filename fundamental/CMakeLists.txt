cmake_minimum_required(VERSION 3.0.2)
project(fundamental)

add_compile_options(-std=c++14)

find_package(catkin REQUIRED COMPONENTS
  geometry_msgs
  nav_msgs
  roscpp
  roslib
  sensor_msgs
  std_msgs
  visualization_msgs
)
find_package(PkgConfig REQUIRED)
pkg_check_modules(PROJ REQUIRED proj)

catkin_package()

include_directories(${catkin_INCLUDE_DIRS} ${PROJ_INCLUDE_DIRS})

add_executable(egoVehicleMarker src/egoVehicleMarker.cpp)
target_link_libraries(egoVehicleMarker ${catkin_LIBRARIES})

add_executable(globalPathPub src/globalPathPub.cpp)
target_link_libraries(globalPathPub ${catkin_LIBRARIES})

add_executable(gpsimu src/gpsimu.cpp)
target_link_libraries(gpsimu ${catkin_LIBRARIES} ${PROJ_LIBRARIES})

install(TARGETS egoVehicleMarker globalPathPub gpsimu
  RUNTIME DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

install(DIRECTORY globalPath/
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}/globalPath
)

install(DIRECTORY launch/
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}/launch
)
