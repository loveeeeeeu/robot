#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <mutex>
#include <string>
#include <vector>

#include <costmap_2d/cost_values.h>
#include <costmap_2d/layer.h>
#include <pluginlib/class_list_macros.h>
#include <ros/ros.h>
#include <visualization_msgs/Marker.h>
#include <geometry_msgs/PointStamped.h>
#include <tf2_geometry_msgs/tf2_geometry_msgs.h>

namespace social_costmap_layer {

class SocialLayer : public costmap_2d::Layer {
 public:
  void onInitialize() override {
    ros::NodeHandle nh("~/" + name_);
    nh.param("max_ttl_s", max_ttl_, 3.0);
    subscriber_ = nh.subscribe("/social_nav/virtual_zone", 1, &SocialLayer::receive, this);
    applied_pub_ = nh.advertise<visualization_msgs::Marker>("/social_nav/social_zone_applied", 5);
    current_ = true;
    enabled_ = true;
  }

  void reset() override {
    std::lock_guard<std::mutex> lock(mutex_);
    active_ = false;
    // Preserve old_bounds_ so the next update clears only this layer's previous area.
  }

  void updateBounds(double, double, double, double* min_x, double* min_y,
                    double* max_x, double* max_y) override {
    std::lock_guard<std::mutex> lock(mutex_);
    const ros::Time now = ros::Time::now();
    if (!last_sim_.isZero() && now < last_sim_) active_ = false;
    last_sim_ = now;
    if (expired(now)) active_ = false;
    if (old_valid_) expand(old_bounds_, min_x, min_y, max_x, max_y);
    if (active_) {
      Bounds next = bounds(points_);
      expand(next, min_x, min_y, max_x, max_y);
      old_bounds_ = next;
      old_valid_ = true;
    } else {
      old_valid_ = false;
    }
  }

  void updateCosts(costmap_2d::Costmap2D& master, int min_i, int min_j, int max_i, int max_j) override {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!active_ || expired(ros::Time::now())) { active_ = false; return; }
    unsigned int applied_cells = 0;
    for (int y = min_j; y < max_j; ++y) for (int x = min_i; x < max_i; ++x) {
      double wx, wy;
      master.mapToWorld(static_cast<unsigned int>(x), static_cast<unsigned int>(y), wx, wy);
      if (contains(wx, wy) && master.getCost(x, y) != costmap_2d::NO_INFORMATION) {
        ++applied_cells;
        if (master.getCost(x, y) < costmap_2d::LETHAL_OBSTACLE)
          master.setCost(x, y, costmap_2d::LETHAL_OBSTACLE);
      }
    }
    if (applied_cells) {
      visualization_msgs::Marker receipt;
      receipt.header.frame_id = layered_costmap_->getGlobalFrameID();
      receipt.header.stamp = ros::Time::now();
      receipt.ns = namespace_;
      receipt.id = last_id_;
      applied_pub_.publish(receipt);
    }
  }

 private:
  struct Bounds { double min_x, min_y, max_x, max_y; };
  using Point = geometry_msgs::Point;
  ros::Subscriber subscriber_;
  ros::Publisher applied_pub_;
  std::mutex mutex_;
  std::vector<Point> points_;
  std::string namespace_;
  int32_t last_id_ = -1;
  bool active_ = false, old_valid_ = false;
  double max_ttl_ = 3.0, ttl_ = 0.0;
  ros::Time stamp_, last_sim_;
  std::chrono::steady_clock::time_point accepted_;
  Bounds old_bounds_{};

  bool expired(const ros::Time& now) const {
    return active_ && (now.isZero() || now < stamp_ || (now - stamp_).toSec() > ttl_ ||
      std::chrono::duration<double>(std::chrono::steady_clock::now() - accepted_).count() > ttl_);
  }
  void receive(const visualization_msgs::Marker::ConstPtr& msg) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (msg->ns.empty() || msg->id < 0) return;
    if (msg->action == visualization_msgs::Marker::DELETE) {
      if (msg->ns == namespace_ && msg->id == last_id_) active_ = false;
      return;
    }
    const std::string frame = msg->header.frame_id.size() && msg->header.frame_id[0] == '/' ?
      msg->header.frame_id.substr(1) : msg->header.frame_id;
    const ros::Time now = ros::Time::now();
    const double age = (now - msg->header.stamp).toSec(), ttl = msg->lifetime.toSec();
    if (msg->action != visualization_msgs::Marker::ADD || frame.empty() ||
        now.isZero() || msg->header.stamp.isZero() || age < -0.2 || age > 1.0 ||
        !std::isfinite(ttl) || ttl <= 0 || ttl > max_ttl_ || msg->points.size() < 3 || msg->points.size() > 64)
      return;
    if (msg->ns == namespace_ && msg->id <= last_id_) return;
    for (const auto& p : msg->points)
      if (!std::isfinite(p.x) || !std::isfinite(p.y) || std::abs(p.x) > 100 || std::abs(p.y) > 100) return;
    std::vector<Point> transformed = msg->points;
    const std::string target = layered_costmap_->getGlobalFrameID();
    if (frame != target) {
      try {
        const auto transform = tf_->lookupTransform(target, frame, msg->header.stamp, ros::Duration(0));
        for (auto& point : transformed) {
          geometry_msgs::PointStamped input, output;
          input.header = msg->header;
          input.point = point;
          tf2::doTransform(input, output, transform);
          point = output.point;
        }
      } catch (const tf2::TransformException&) { return; }
    }
    namespace_ = msg->ns;
    last_id_ = msg->id;
    stamp_ = msg->header.stamp;
    ttl_ = ttl;
    accepted_ = std::chrono::steady_clock::now();
    points_ = transformed;
    active_ = true;
  }
  static Bounds bounds(const std::vector<Point>& pts) {
    Bounds b{pts[0].x, pts[0].y, pts[0].x, pts[0].y};
    for (const auto& p : pts) {
      b.min_x = std::min(b.min_x, p.x); b.max_x = std::max(b.max_x, p.x);
      b.min_y = std::min(b.min_y, p.y); b.max_y = std::max(b.max_y, p.y);
    }
    return b;
  }
  static void expand(const Bounds& b, double* x0, double* y0, double* x1, double* y1) {
    *x0 = std::min(*x0, b.min_x); *y0 = std::min(*y0, b.min_y);
    *x1 = std::max(*x1, b.max_x); *y1 = std::max(*y1, b.max_y);
  }
  bool contains(double x, double y) const {
    bool inside = false;
    for (size_t i = 0, j = points_.size() - 1; i < points_.size(); j = i++) {
      const auto& a = points_[i]; const auto& b = points_[j];
      if ((a.y > y) != (b.y > y) && x < (b.x - a.x) * (y - a.y) / (b.y - a.y) + a.x)
        inside = !inside;
    }
    return inside;
  }
};
}

PLUGINLIB_EXPORT_CLASS(social_costmap_layer::SocialLayer, costmap_2d::Layer)
