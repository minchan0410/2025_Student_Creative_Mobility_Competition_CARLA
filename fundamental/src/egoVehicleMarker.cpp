#include <ros/ros.h>
#include <visualization_msgs/Marker.h>

int main(int argc, char** argv) {
    ros::init(argc, argv, "ego_vehicle_marker");
    ros::NodeHandle node;
    ros::Publisher pub = node.advertise<visualization_msgs::Marker>(
        "/ego_vehicle/vehicle_marker", 1, true);

    visualization_msgs::Marker marker;
    marker.header.frame_id = "ego_vehicle";
    marker.ns = "ego_vehicle";
    marker.type = visualization_msgs::Marker::CUBE;
    marker.action = visualization_msgs::Marker::ADD;
    marker.pose.position.y = 0.00006;
    marker.pose.position.z = 0.67719;
    marker.pose.orientation.w = 1.0;
    marker.scale.x = 2.20730;
    marker.scale.y = 1.48092;
    marker.scale.z = 1.37602;
    marker.color.r = 0.1;
    marker.color.g = 0.65;
    marker.color.b = 1.0;
    marker.color.a = 0.9;
    marker.frame_locked = true;

    ros::Rate rate(30);
    while (ros::ok()) {
        marker.header.stamp = ros::Time::now();
        pub.publish(marker);
        rate.sleep();
    }
}
