#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include <cv_bridge/cv_bridge.h>
#include <nav_msgs/OccupancyGrid.h>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <ros/ros.h>
#include <sensor_msgs/Image.h>
#include <sensor_msgs/image_encodings.h>
#include <std_msgs/Header.h>

namespace {

const int IMAGE_WIDTH = 800;
const int IMAGE_HEIGHT = 600;
const int OUTPUT_WIDTH = 480;
const int OUTPUT_HEIGHT = 480;
const double HORIZONTAL_FOV_DEG = 100.0;
const double SVM_HZ = 30.0;

const double X_MIN_M = -8.0;
const double X_MAX_M = 8.0;
const double Y_MIN_M = -8.0;
const double Y_MAX_M = 8.0;
const double PIXELS_PER_METER = 30.0;

const double VEHICLE_FRONT_M = 1.103647207217307;
const double VEHICLE_REAR_M = 1.1036479721497585;
const double VEHICLE_LEFT_M = 0.7404012668739597;
const double VEHICLE_RIGHT_M = 0.7405184518684109;

const char* SVM_TOPIC = "/ego_vehicle/svm";
const char* SVM_OCC_TOPIC = "/ego_vehicle/svmOcc";

struct Camera {
    Camera(
        const std::string& topic_in,
        const cv::Vec3d& position_in,
        const cv::Vec3d& rpy_deg_in)
        : topic(topic_in), position(position_in), rpy_deg(rpy_deg_in) {}

    std::string topic;
    cv::Vec3d position;
    cv::Vec3d rpy_deg;
    cv::Mat image;
    cv::Mat map_x;
    cv::Mat map_y;
    cv::Mat weight;
    cv::Mat weight_3ch;
    bool ready = false;
};

double degToRad(double degree) {
    return degree * std::acos(-1.0) / 180.0;
}

cv::Matx33d rotationMatrix(const cv::Vec3d& rpy_deg) {
    const double roll = degToRad(rpy_deg[0]);
    const double pitch = degToRad(rpy_deg[1]);
    const double yaw = degToRad(rpy_deg[2]);

    const double cr = std::cos(roll);
    const double sr = std::sin(roll);
    const double cp = std::cos(pitch);
    const double sp = std::sin(pitch);
    const double cy = std::cos(yaw);
    const double sy = std::sin(yaw);

    const cv::Matx33d rx(1, 0, 0, 0, cr, -sr, 0, sr, cr);
    const cv::Matx33d ry(cp, 0, sp, 0, 1, 0, -sp, 0, cp);
    const cv::Matx33d rz(cy, -sy, 0, sy, cy, 0, 0, 0, 1);
    return rz * ry * rx;
}

}  // namespace

class SurroundViewMonitor {
public:
    SurroundViewMonitor() {
        output_width_ = OUTPUT_WIDTH;
        output_height_ = OUTPUT_HEIGHT;

        cameras_ = {
            {"/carla/ego_vehicle/rgb_front/image", {0.9, 0.0, 1.3}, {0.0, 30.0, 0.0}},
            {"/carla/ego_vehicle/rgb_rear/image", {-0.9, 0.0, 1.3}, {0.0, 30.0, -180.0}},
            {"/carla/ego_vehicle/rgb_right/image", {0.0, -0.6, 1.3}, {0.0, 30.0, -90.0}},
            {"/carla/ego_vehicle/rgb_left/image", {0.0, 0.6, 1.3}, {0.0, 30.0, 90.0}},
        };

        for (auto& camera : cameras_) {
            makeProjectionMap(camera);
        }
        makeNormalizer();

        for (std::size_t i = 0; i < cameras_.size(); ++i) {
            subscribers_.push_back(nh_.subscribe<sensor_msgs::Image>(
                cameras_[i].topic,
                1,
                [this, i](const sensor_msgs::ImageConstPtr& msg) { imageCallback(msg, i); }));
        }

        svm_pub_ = nh_.advertise<sensor_msgs::Image>(SVM_TOPIC, 1);
        svm_occ_pub_ = nh_.advertise<nav_msgs::OccupancyGrid>(SVM_OCC_TOPIC, 1);
        timer_ = nh_.createTimer(
            ros::Duration(1.0 / SVM_HZ),
            &SurroundViewMonitor::timerCallback,
            this);
    }

private:
    void makeProjectionMap(Camera& camera) {
        camera.map_x = cv::Mat(output_height_, output_width_, CV_32FC1);
        camera.map_y = cv::Mat(output_height_, output_width_, CV_32FC1);
        camera.weight = cv::Mat::zeros(output_height_, output_width_, CV_32FC1);

        const double focal =
            IMAGE_WIDTH / (2.0 * std::tan(degToRad(HORIZONTAL_FOV_DEG) / 2.0));
        const cv::Matx33d rotation = rotationMatrix(camera.rpy_deg);

        for (int row = 0; row < output_height_; ++row) {
            for (int col = 0; col < output_width_; ++col) {
                // 출력 픽셀을 ego 기준 지면 좌표(x 전방, y 좌측)로 바꾼다.
                const double ground_x = X_MAX_M - (row + 0.5) / PIXELS_PER_METER;
                const double ground_y = Y_MAX_M - (col + 0.5) / PIXELS_PER_METER;
                const cv::Vec3d p(
                    ground_x - camera.position[0],
                    ground_y - camera.position[1],
                    -camera.position[2]);

                const double cx = p[0] * rotation(0, 0) + p[1] * rotation(1, 0) + p[2] * rotation(2, 0);
                const double cy = p[0] * rotation(0, 1) + p[1] * rotation(1, 1) + p[2] * rotation(2, 1);
                const double cz = p[0] * rotation(0, 2) + p[1] * rotation(1, 2) + p[2] * rotation(2, 2);

                const double depth = std::max(cx, 1e-6);
                const double src_x = IMAGE_WIDTH / 2.0 - focal * cy / depth;
                const double src_y = IMAGE_HEIGHT / 2.0 - focal * cz / depth;

                camera.map_x.at<float>(row, col) = src_x;
                camera.map_y.at<float>(row, col) = src_y;

                if (cx <= 0.05 || src_x < 0 || src_x >= IMAGE_WIDTH - 1 ||
                    src_y < 0 || src_y >= IMAGE_HEIGHT - 1) {
                    continue;
                }

                // 겹치는 영역에서는 카메라 중심에 가까운 픽셀을 더 믿는다.
                const double center = 1.0 - std::abs(src_x - IMAGE_WIDTH / 2.0) / (IMAGE_WIDTH / 2.0);
                const double weight = std::max(0.01, std::min(1.0, center));
                camera.weight.at<float>(row, col) = weight * weight;
            }
        }

        std::vector<cv::Mat> channels(3, camera.weight);
        cv::merge(channels, camera.weight_3ch);
    }

    void makeNormalizer() {
        cv::Mat total_weight = cv::Mat::zeros(output_height_, output_width_, CV_32FC1);
        for (const auto& camera : cameras_) {
            total_weight += camera.weight;
        }

        cv::Mat inverse_weight = cv::Mat::zeros(output_height_, output_width_, CV_32FC1);
        cv::divide(1.0, total_weight, inverse_weight, 1.0, CV_32FC1);
        inverse_weight.setTo(0.0f, total_weight <= 0.0f);

        std::vector<cv::Mat> channels(3, inverse_weight);
        cv::merge(channels, normalizer_3ch_);
    }

    bool allReady() const {
        for (const auto& camera : cameras_) {
            if (!camera.ready) {
                return false;
            }
        }
        return true;
    }

    void drawVehicle(cv::Mat& image) const {
        const int cx = output_width_ / 2;
        const int cy = output_height_ / 2;
        const int front = std::round(VEHICLE_FRONT_M * PIXELS_PER_METER);
        const int rear = std::round(VEHICLE_REAR_M * PIXELS_PER_METER);
        const int left = std::round(VEHICLE_LEFT_M * PIXELS_PER_METER);
        const int right = std::round(VEHICLE_RIGHT_M * PIXELS_PER_METER);

        // 실제 Microlino 크기의 자차 영역은 검은색으로 비운다.
        cv::rectangle(
            image,
            cv::Point(cx - left, cy - front),
            cv::Point(cx + right, cy + rear),
            cv::Scalar(0, 0, 0),
            cv::FILLED);
    }

    cv::Mat makeAroundView() const {
        cv::Mat color_sum = cv::Mat::zeros(output_height_, output_width_, CV_32FC3);

        for (const auto& camera : cameras_) {
            cv::Mat image = camera.image;
            if (image.size() != cv::Size(IMAGE_WIDTH, IMAGE_HEIGHT)) {
                cv::resize(image, image, cv::Size(IMAGE_WIDTH, IMAGE_HEIGHT));
            }

            // 각 카메라 영상을 같은 bird-eye 좌표계로 변환한다.
            cv::Mat warped;
            cv::remap(image, warped, camera.map_x, camera.map_y, cv::INTER_LINEAR);

            cv::Mat warped_f;
            warped.convertTo(warped_f, CV_32FC3);

            cv::Mat weighted;
            cv::multiply(warped_f, camera.weight_3ch, weighted);
            color_sum += weighted;
        }

        // 미리 만든 normalizer로 픽셀별 나눗셈을 OpenCV 연산으로 처리한다.
        cv::Mat normalized;
        cv::multiply(color_sum, normalizer_3ch_, normalized);

        cv::Mat result;
        normalized.convertTo(result, CV_8UC3);
        drawVehicle(result);
        return result;
    }

    nav_msgs::OccupancyGrid makeImageGrid(const cv::Mat& image, const std_msgs::Header& header) const {
        cv::Mat gray;
        cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);

        // 이미지 좌표(row=x, col=y)를 OccupancyGrid 좌표(x, y)에 맞춘다.
        cv::Mat flipped;
        cv::flip(gray, flipped, -1);

        cv::Mat grid_image;
        cv::transpose(flipped, grid_image);

        cv::Mat cost_image;
        grid_image.convertTo(cost_image, CV_8UC1, 100.0 / 255.0);

        nav_msgs::OccupancyGrid grid;
        grid.header = header;
        grid.info.map_load_time = ros::Time::now();
        grid.info.resolution = (X_MAX_M - X_MIN_M) / static_cast<double>(output_height_);
        grid.info.width = static_cast<uint32_t>(cost_image.cols);
        grid.info.height = static_cast<uint32_t>(cost_image.rows);
        grid.info.origin.position.x = X_MIN_M;
        grid.info.origin.position.y = Y_MIN_M;
        grid.info.origin.position.z = 0.0;
        grid.info.origin.orientation.w = 1.0;
        grid.data.resize(cost_image.total());

        for (int row = 0; row < cost_image.rows; ++row) {
            const uint8_t* src = cost_image.ptr<uint8_t>(row);
            for (int col = 0; col < cost_image.cols; ++col) {
                grid.data[row * cost_image.cols + col] = static_cast<int8_t>(src[col]);
            }
        }

        return grid;
    }

    void publish() {
        if (!allReady()) {
            return;
        }

        cv::Mat svm = makeAroundView();
        std_msgs::Header header;
        header.stamp = latest_stamp_.isZero() ? ros::Time::now() : latest_stamp_;
        header.frame_id = "ego_vehicle";
        svm_pub_.publish(
            cv_bridge::CvImage(header, sensor_msgs::image_encodings::BGR8, svm).toImageMsg());
        svm_occ_pub_.publish(makeImageGrid(svm, header));
    }

    void imageCallback(const sensor_msgs::ImageConstPtr& msg, std::size_t index) {
        cv_bridge::CvImageConstPtr cv_image = cv_bridge::toCvShare(msg);
        const cv::Mat& image = cv_image->image;

        // 콜백에서는 이미지만 저장하고 SVM 생성은 Timer에서 한다.
        if (image.channels() == 4) {
            cv::cvtColor(image, cameras_[index].image, cv::COLOR_BGRA2BGR);
        } else if (image.channels() == 3 && msg->encoding == sensor_msgs::image_encodings::RGB8) {
            cv::cvtColor(image, cameras_[index].image, cv::COLOR_RGB2BGR);
        } else if (image.channels() == 3) {
            cameras_[index].image = image.clone();
        } else if (image.channels() == 1) {
            cv::cvtColor(image, cameras_[index].image, cv::COLOR_GRAY2BGR);
        } else {
            return;
        }

        cameras_[index].ready = true;
        latest_stamp_ = msg->header.stamp;
    }

    void timerCallback(const ros::TimerEvent&) {
        publish();
    }

    ros::NodeHandle nh_;
    ros::Publisher svm_pub_;
    ros::Publisher svm_occ_pub_;
    ros::Timer timer_;
    std::vector<ros::Subscriber> subscribers_;
    std::vector<Camera> cameras_;
    cv::Mat normalizer_3ch_;
    ros::Time latest_stamp_;
    int output_width_;
    int output_height_;
};

int main(int argc, char** argv) {
    ros::init(argc, argv, "svm");
    SurroundViewMonitor svm;
    ros::spin();
    return 0;
}
