#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include <nav_msgs/OccupancyGrid.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl_conversions/pcl_conversions.h>
#include <ros/ros.h>
#include <sensor_msgs/PointCloud2.h>

class EgoOccupancyGrid {
public:
    EgoOccupancyGrid() {
        setParameters();

        front_lidar_sub_ = nh_.subscribe(
            front_lidar_topic_, 1, &EgoOccupancyGrid::frontLidarCallback, this);
        rear_lidar_sub_ = nh_.subscribe(
            rear_lidar_topic_, 1, &EgoOccupancyGrid::rearLidarCallback, this);
        grid_pub_ = nh_.advertise<nav_msgs::OccupancyGrid>(output_topic_, 1);
    }

private:
    struct LidarMount {
        double x;
        double y;
        double z;
        double yaw;
    };

    void setParameters() {
        // 토픽 이름
        front_lidar_topic_ = "/carla/ego_vehicle/lidar_front";
        rear_lidar_topic_ = "/carla/ego_vehicle/lidar_rear";
        output_topic_ = "ego_vehicle/occ_map";
        frame_id_ = "ego_vehicle";

        // ego_vehicle 기준 라이다 장착 위치
        front_lidar_mount_ = {0.9, 0.0, 1.0, 0.0};
        rear_lidar_mount_ = {-0.9, 0.0, 1.0, 0.0};

        // OccupancyGrid 기본 설정
        resolution_ = 0.1;
        width_ = 200;
        height_ = 200;
        origin_x_ = -10.0;
        origin_y_ = -10.0;
        origin_z_ = 0.1;

        // 포인트 필터와 장애물 확장 설정
        min_z_ = -0.75;
        max_z_ = 2.0;
        inflation_radius_ = 0.2;

        // 자차 영역 제거 설정
        clear_ego_footprint_ = true;
        ego_front_ = 1.2;
        ego_rear_ = 1.2;
        ego_left_ = 1;
        ego_right_ = 1;
    }

    void resetGrid(const ros::Time& stamp) {
        grid_.header.stamp = stamp;
        grid_.header.frame_id = frame_id_;
        grid_.info.map_load_time = ros::Time::now();
        grid_.info.resolution = resolution_;
        grid_.info.width = width_;
        grid_.info.height = height_;
        grid_.info.origin.position.x = origin_x_;
        grid_.info.origin.position.y = origin_y_;
        grid_.info.origin.position.z = origin_z_;
        grid_.info.origin.orientation.w = 1.0;
        grid_.data.assign(static_cast<std::size_t>(width_ * height_), 0);
    }

    bool isValidGrid() const {
        return resolution_ > 0.0 && width_ > 0 && height_ > 0;
    }

    bool isInsideGrid(const int x, const int y) const {
        return x >= 0 && x < width_ && y >= 0 && y < height_;
    }

    int toIndex(const int x, const int y) const {
        return y * width_ + x;
    }

    bool pointToCell(const double x, const double y, int& cell_x, int& cell_y) const {
        cell_x = static_cast<int>(std::floor((x - origin_x_) / resolution_));
        cell_y = static_cast<int>(std::floor((y - origin_y_) / resolution_));
        return isInsideGrid(cell_x, cell_y);
    }

    void transformToEgoFrame(
        const pcl::PointXYZ& point,
        const LidarMount& mount,
        double& ego_x,
        double& ego_y) const
    {
        const double cos_yaw = std::cos(mount.yaw);
        const double sin_yaw = std::sin(mount.yaw);

        ego_x = mount.x + cos_yaw * point.x - sin_yaw * point.y;
        ego_y = mount.y + sin_yaw * point.x + cos_yaw * point.y;
    }

    void markOccupiedCells(
        const pcl::PointCloud<pcl::PointXYZ>& cloud,
        const LidarMount& mount)
    {
        for (const auto& point : cloud.points) {
            if (!std::isfinite(point.x) || !std::isfinite(point.y) || !std::isfinite(point.z)) {
                continue;
            }

            // 라이다 기준 z값으로 바닥과 높은 점을 제외한다.
            if (point.z < min_z_ || point.z > max_z_) {
                continue;
            }

            double ego_x = 0.0;
            double ego_y = 0.0;
            transformToEgoFrame(point, mount, ego_x, ego_y);

            int cell_x = 0;
            int cell_y = 0;
            if (pointToCell(ego_x, ego_y, cell_x, cell_y)) {
                grid_.data[toIndex(cell_x, cell_y)] = 100;
            }
        }
    }

    void inflateObstacles() {
        if (inflation_radius_ <= 0.0) {
            return;
        }

        const std::vector<int8_t> original = grid_.data;
        const int inflation_cells = static_cast<int>(std::ceil(inflation_radius_ / resolution_));

        for (int y = 0; y < height_; ++y) {
            for (int x = 0; x < width_; ++x) {
                if (original[toIndex(x, y)] != 100) {
                    continue;
                }

                // 장애물 주변 셀에 여유 공간을 둔다.
                for (int dy = -inflation_cells; dy <= inflation_cells; ++dy) {
                    for (int dx = -inflation_cells; dx <= inflation_cells; ++dx) {
                        const int nx = x + dx;
                        const int ny = y + dy;

                        if (!isInsideGrid(nx, ny)) {
                            continue;
                        }

                        const double distance = std::hypot(dx, dy) * resolution_;
                        if (distance <= inflation_radius_ && grid_.data[toIndex(nx, ny)] != 100) {
                            grid_.data[toIndex(nx, ny)] = 99;
                        }
                    }
                }
            }
        }
    }

    void clearEgoFootprint() {
        if (!clear_ego_footprint_) {
            return;
        }

        int min_x = 0;
        int min_y = 0;
        int max_x = 0;
        int max_y = 0;
        pointToCell(-ego_rear_, -ego_right_, min_x, min_y);
        pointToCell(ego_front_, ego_left_, max_x, max_y);

        min_x = std::max(0, min_x);
        min_y = std::max(0, min_y);
        max_x = std::min(width_ - 1, max_x);
        max_y = std::min(height_ - 1, max_y);

        // 자차 주변 셀은 비워 자기 차량을 장애물로 보지 않게 한다.
        for (int y = min_y; y <= max_y; ++y) {
            for (int x = min_x; x <= max_x; ++x) {
                grid_.data[toIndex(x, y)] = 0;
            }
        }
    }

    ros::Time getGridStamp() const {
        if (!front_cloud_ && !rear_cloud_) {
            return ros::Time::now();
        }
        if (!front_cloud_) {
            return rear_cloud_->header.stamp;
        }
        if (!rear_cloud_) {
            return front_cloud_->header.stamp;
        }
        return front_cloud_->header.stamp > rear_cloud_->header.stamp
            ? front_cloud_->header.stamp
            : rear_cloud_->header.stamp;
    }

    void publishMergedGrid() {
        if (!isValidGrid()) {
            ROS_WARN_THROTTLE(1.0, "OccupancyGrid 설정이 올바르지 않습니다.");
            return;
        }

        if (!front_cloud_ || !rear_cloud_) {
            return;
        }

        pcl::PointCloud<pcl::PointXYZ> front_cloud;
        pcl::PointCloud<pcl::PointXYZ> rear_cloud;
        pcl::fromROSMsg(*front_cloud_, front_cloud);
        pcl::fromROSMsg(*rear_cloud_, rear_cloud);

        resetGrid(getGridStamp());
        markOccupiedCells(front_cloud, front_lidar_mount_);
        markOccupiedCells(rear_cloud, rear_lidar_mount_);
        inflateObstacles();
        clearEgoFootprint();

        grid_pub_.publish(grid_);
    }

    void frontLidarCallback(const sensor_msgs::PointCloud2ConstPtr& msg) {
        front_cloud_ = msg;
        publishMergedGrid();
    }

    void rearLidarCallback(const sensor_msgs::PointCloud2ConstPtr& msg) {
        rear_cloud_ = msg;
        publishMergedGrid();
    }

    ros::NodeHandle nh_;
    ros::Subscriber front_lidar_sub_;
    ros::Subscriber rear_lidar_sub_;
    ros::Publisher grid_pub_;
    nav_msgs::OccupancyGrid grid_;
    sensor_msgs::PointCloud2ConstPtr front_cloud_;
    sensor_msgs::PointCloud2ConstPtr rear_cloud_;

    std::string front_lidar_topic_;
    std::string rear_lidar_topic_;
    std::string output_topic_;
    std::string frame_id_;
    LidarMount front_lidar_mount_;
    LidarMount rear_lidar_mount_;

    double resolution_;
    int width_;
    int height_;
    double origin_x_;
    double origin_y_;
    double origin_z_;
    double min_z_;
    double max_z_;
    double inflation_radius_;
    bool clear_ego_footprint_;
    double ego_front_;
    double ego_rear_;
    double ego_left_;
    double ego_right_;
};

int main(int argc, char** argv) {
    ros::init(argc, argv, "ego_occ_grid");

    EgoOccupancyGrid ego_occupancy_grid;
    ros::spin();

    return 0;
}
