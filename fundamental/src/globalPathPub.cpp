#include <fstream>

#include <geometry_msgs/PoseStamped.h>
#include <nav_msgs/Path.h>
#include <ros/package.h>
#include <ros/ros.h>

int main(int argc, char** argv) {
    ros::init(argc, argv, "global_path_pub");
    ros::NodeHandle node;
    ros::Publisher pub = node.advertise<nav_msgs::Path>("/global_path", 1, true);

    std::ifstream file(ros::package::getPath("fundamental") +
                       "/globalPath/kcity_1.csv");
    if (!file) {
        ROS_ERROR("Cannot open kcity_1.csv");
        return 1;
    }

    nav_msgs::Path path;
    path.header.frame_id = "map";
    double x, y;
    char comma;
    while (file >> x >> comma >> y) {
        geometry_msgs::PoseStamped pose;
        pose.header.frame_id = "map";
        pose.pose.position.x = x - 302463.44087266;
        pose.pose.position.y = y - 4123599.08866620;
        pose.pose.position.z = 0.2;
        pose.pose.orientation.w = 1.0;
        path.poses.push_back(pose);
    }

    ROS_INFO("Publishing %zu global path points at 10 Hz", path.poses.size());
    ros::Rate rate(30);
    while (ros::ok()) {
        path.header.stamp = ros::Time::now();
        for (auto& pose : path.poses) pose.header.stamp = path.header.stamp;
        pub.publish(path);
        rate.sleep();
    }
}
