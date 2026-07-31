#include <cmath>

#include <geometry_msgs/PointStamped.h>
#include <proj.h>
#include <ros/ros.h>
#include <sensor_msgs/Imu.h>
#include <sensor_msgs/NavSatFix.h>
#include <std_msgs/Float64.h>

class GpsImu {
public:
    GpsImu() {
        context_ = proj_context_create();
        PJ* raw = proj_create_crs_to_crs(
            context_, "EPSG:4326", "EPSG:32652", nullptr);
        transform_ = proj_normalize_for_visualization(context_, raw);
        proj_destroy(raw);

        utm_pub_ = node_.advertise<geometry_msgs::PointStamped>(
            "/ego_vehicle/utm", 10);
        yaw_pub_ = node_.advertise<std_msgs::Float64>(
            "/ego_vehicle/yaw", 10);

        gps_sub_ = node_.subscribe(
            "/carla/ego_vehicle/gnss", 10, &GpsImu::gpsCallback, this);
        imu_sub_ = node_.subscribe(
            "/carla/ego_vehicle/imu", 10, &GpsImu::imuCallback, this);
    }

    ~GpsImu() {
        proj_destroy(transform_);
        proj_context_destroy(context_);
    }

private:
    void gpsCallback(const sensor_msgs::NavSatFixConstPtr& gps) {
        if (transform_ == nullptr ||
            !std::isfinite(gps->latitude) ||
            !std::isfinite(gps->longitude)) {
            return;
        }

        const PJ_COORD input = proj_coord(
            gps->longitude, gps->latitude, gps->altitude, 0.0);
        const PJ_COORD output = proj_trans(transform_, PJ_FWD, input);

        geometry_msgs::PointStamped utm;
        utm.header = gps->header;
        utm.header.frame_id = "utm_52N";
        utm.point.x = output.xyz.x;
        utm.point.y = output.xyz.y;
        utm.point.z = gps->altitude;
        utm_pub_.publish(utm);
    }

    void imuCallback(const sensor_msgs::ImuConstPtr& imu) {
        const auto& q = imu->orientation;

        // The CARLA IMU quaternion already includes the initial spawn angle.
        std_msgs::Float64 yaw;
        yaw.data = std::atan2(
            2.0 * (q.w * q.z + q.x * q.y),
            1.0 - 2.0 * (q.y * q.y + q.z * q.z));
        yaw_pub_.publish(yaw);
    }

    ros::NodeHandle node_;
    ros::Subscriber gps_sub_;
    ros::Subscriber imu_sub_;
    ros::Publisher utm_pub_;
    ros::Publisher yaw_pub_;
    PJ_CONTEXT* context_ = nullptr;
    PJ* transform_ = nullptr;
};

int main(int argc, char** argv) {
    ros::init(argc, argv, "gpsimu");
    GpsImu node;
    ros::spin();
    return 0;
}
