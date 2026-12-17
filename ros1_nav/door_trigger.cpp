// Gazebo only. The actor starts on actual robot progress, never on a ROS request.
#include <gazebo/gazebo.hh>
#include <gazebo/physics/physics.hh>
#include <gazebo/physics/Actor.hh>
#include <functional>

namespace gazebo {
class DoorTrigger : public ModelPlugin {
  physics::ActorPtr actor;
  event::ConnectionPtr connection;
  double trigger;
  bool played = false;
 public:
  void Load(physics::ModelPtr model, sdf::ElementPtr sdf) override {
    actor = boost::dynamic_pointer_cast<physics::Actor>(model);
    trigger = sdf->Get<double>("trigger_x");
    if (actor)
      connection = event::Events::ConnectWorldUpdateBegin(
          std::bind(&DoorTrigger::step, this));
  }
  void Reset() override { played = false; }
  void step() {
    if (played) return;
    auto robot = actor->GetWorld()->ModelByName("turtlebot3_burger");
    if (robot && robot->WorldPose().Pos().X() >= trigger) {
      played = true;
      actor->Play();
      std::cerr << "door_trigger robot_x=" << robot->WorldPose().Pos().X()
                << " sim=" << actor->GetWorld()->SimTime().Double() << std::endl;
    }
  }
};
GZ_REGISTER_MODEL_PLUGIN(DoorTrigger)
}
