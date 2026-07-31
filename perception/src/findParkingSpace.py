#!/usr/bin/env python3
import os

import cv2
import numpy as np
import rospy
from geometry_msgs.msg import Point
from sensor_msgs.msg import Image
from ultralytics import YOLO
from visualization_msgs.msg import Marker, MarkerArray


INPUT_TOPIC = "/ego_vehicle/svm"
OUTPUT_TOPIC = "/ego_vehicle/svm_ParkingSpace"
MARKER_TOPIC = "/ego_vehicle/svm_ParkingSpace_markers"
MODEL_PATH = (
    "/home/minchan/Desktop/carla_kcity/2025_autonomous_driving_competition/"
    "src/perception/checkpoint/parking_space_best.pt"
)
DEVICE = 0
IMGSZ = 480
CONF = 0.25
FREE_CLASS_ID = 0

X_MAX_M = 8.0
Y_MAX_M = 8.0
PIXELS_PER_METER = 30.0
TEXT_REAR_OFFSET_M = 0.45


def yaw_to_quaternion(yaw):
    q = Marker().pose.orientation
    q.z = np.sin(yaw * 0.5)
    q.w = np.cos(yaw * 0.5)
    return q


def image_msg_to_bgr(msg):
    encoding = msg.encoding.lower()
    channels_by_encoding = {
        "bgr8": 3,
        "rgb8": 3,
        "bgra8": 4,
        "rgba8": 4,
        "mono8": 1,
    }
    if encoding not in channels_by_encoding:
        raise ValueError("unsupported image encoding: {}".format(msg.encoding))

    channels = channels_by_encoding[encoding]
    data = np.frombuffer(msg.data, dtype=np.uint8)
    row_width = msg.width * channels

    if msg.step:
        image = data.reshape(msg.height, msg.step)[:, :row_width]
        if channels > 1:
            image = image.reshape(msg.height, msg.width, channels)
    elif channels > 1:
        image = data.reshape(msg.height, msg.width, channels)
    else:
        image = data.reshape(msg.height, msg.width)

    if encoding == "rgb8":
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    elif encoding == "bgra8":
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    elif encoding == "rgba8":
        image = cv2.cvtColor(image, cv2.COLOR_RGBA2BGR)
    elif encoding == "mono8":
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    return np.ascontiguousarray(image)


def bgr_to_image_msg(image, header):
    msg = Image()
    msg.header = header
    msg.height = image.shape[0]
    msg.width = image.shape[1]
    msg.encoding = "bgr8"
    msg.is_bigendian = 0
    msg.step = msg.width * 3
    msg.data = image.tobytes()
    return msg


def pixel_to_ego(u, v):
    x = X_MAX_M - (v + 0.5) / PIXELS_PER_METER
    y = Y_MAX_M - (u + 0.5) / PIXELS_PER_METER
    return x, y


def parking_yaw_from_corners(corners):
    ego_points = [pixel_to_ego(u, v) for u, v in corners]
    edges = []
    for i in range(4):
        x1, y1 = ego_points[i]
        x2, y2 = ego_points[(i + 1) % 4]
        length = np.hypot(x2 - x1, y2 - y1)
        yaw = np.arctan2(y2 - y1, x2 - x1)
        edges.append((length, yaw))

    # The parking target yaw follows the longer OBB edge direction.
    yaw = max(edges, key=lambda item: item[0])[1]
    if yaw > np.pi / 2.0:
        yaw -= np.pi
    elif yaw < -np.pi / 2.0:
        yaw += np.pi
    return yaw


def make_free_space_markers(result, header):
    markers = MarkerArray()

    clear = Marker()
    clear.header = header
    clear.header.frame_id = header.frame_id or "ego_vehicle"
    clear.ns = "parking_free"
    clear.action = Marker.DELETEALL
    markers.markers.append(clear)

    if result.obb is None or result.obb.xyxyxyxy is None:
        return markers

    corners_list = result.obb.xyxyxyxy.cpu().numpy()
    class_list = result.obb.cls.cpu().numpy().astype(int)
    conf_list = result.obb.conf.cpu().numpy()

    marker_id = 0
    for corners, class_id, conf in zip(corners_list, class_list, conf_list):
        if class_id != FREE_CLASS_ID:
            continue

        center_u, center_v = corners.mean(axis=0)
        x, y = pixel_to_ego(center_u, center_v)
        yaw = parking_yaw_from_corners(corners)
        orientation = yaw_to_quaternion(yaw)

        box = Marker()
        box.header = header
        box.header.frame_id = header.frame_id or "ego_vehicle"
        box.ns = "parking_free_box"
        box.id = marker_id
        box.type = Marker.LINE_STRIP
        box.action = Marker.ADD
        box.pose.orientation.w = 1.0
        box.scale.x = 0.08
        box.color.r = 0.0
        box.color.g = 1.0
        box.color.b = 0.0
        box.color.a = 1.0
        box.lifetime = rospy.Duration(0.2)
        for u, v in np.vstack([corners, corners[0]]):
            point = Point()
            point.x, point.y = pixel_to_ego(u, v)
            point.z = 0.12
            box.points.append(point)
        markers.markers.append(box)
        marker_id += 1

        marker = Marker()
        marker.header = header
        marker.header.frame_id = header.frame_id or "ego_vehicle"
        marker.ns = "parking_free"
        marker.id = marker_id
        marker.type = Marker.SPHERE
        marker.action = Marker.ADD
        marker.pose.position.x = x
        marker.pose.position.y = y
        marker.pose.position.z = 0.25
        marker.pose.orientation = orientation
        marker.scale.x = 0.45
        marker.scale.y = 0.45
        marker.scale.z = 0.45
        marker.color.r = 0.0
        marker.color.g = 1.0
        marker.color.b = 0.0
        marker.color.a = 0.9
        marker.lifetime = rospy.Duration(0.2)
        markers.markers.append(marker)
        marker_id += 1

        text = Marker()
        text.header = marker.header
        text.ns = "parking_free_text"
        text.id = marker_id
        text.type = Marker.TEXT_VIEW_FACING
        text.action = Marker.ADD
        text.pose.position.x = x - TEXT_REAR_OFFSET_M
        text.pose.position.y = y
        text.pose.position.z = 0.85
        text.pose.orientation = orientation
        text.scale.z = 0.45
        text.color.r = 0.0
        text.color.g = 1.0
        text.color.b = 0.0
        text.color.a = 1.0
        text.text = "free {:.2f}m {:.2f}m {:.0f}deg".format(x, y, np.degrees(yaw))
        text.lifetime = rospy.Duration(0.2)
        markers.markers.append(text)
        marker_id += 1

    return markers


class FindParkingSpace:
    def __init__(self):
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(MODEL_PATH)

        self.model = YOLO(MODEL_PATH)
        self.pub = rospy.Publisher(OUTPUT_TOPIC, Image, queue_size=1)
        self.marker_pub = rospy.Publisher(MARKER_TOPIC, MarkerArray, queue_size=1)
        self.sub = rospy.Subscriber(
            INPUT_TOPIC,
            Image,
            self.callback,
            queue_size=1,
            buff_size=2**24,
        )
        rospy.loginfo(
            "findParkingSpace: %s -> %s, markers=%s, model=%s, device=%s",
            INPUT_TOPIC,
            OUTPUT_TOPIC,
            MARKER_TOPIC,
            MODEL_PATH,
            DEVICE,
        )

    def callback(self, msg):
        try:
            image = image_msg_to_bgr(msg)
            result = self.model.predict(
                source=image,
                imgsz=IMGSZ,
                conf=CONF,
                device=DEVICE,
                verbose=False,
            )[0]
            annotated = result.plot()
            self.pub.publish(bgr_to_image_msg(annotated, msg.header))
            self.marker_pub.publish(make_free_space_markers(result, msg.header))
        except Exception as exc:
            rospy.logwarn_throttle(1.0, "findParkingSpace failed: %s", exc)


def main():
    rospy.init_node("find_parking_space")
    FindParkingSpace()
    rospy.spin()


if __name__ == "__main__":
    main()
