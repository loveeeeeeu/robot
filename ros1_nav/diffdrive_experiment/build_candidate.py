"""Generate an experimental Gazebo plugin from the retained upstream BSD source."""
from pathlib import Path
import hashlib

source = Path("/workspace/ros1_nav/diffdrive_experiment/gazebo_ros_diff_drive_upstream.cpp")
raw = source.read_bytes()
expected = "8a5743caf5e0b67663d949069c30f8ff68d81baa5929bca4a06671d2eb42e725"
if hashlib.sha256(raw).hexdigest() != expected:
    raise RuntimeError("upstream source changed; review before applying experiment")
text = raw.decode("utf-8")
start = text.index("        if ( wheel_accel == 0 ||")
end = text.index("        last_update_time_+=", start)
replacement = '''        // Experimental change: derive each limited wheel command from its own
        // measured speed. Never accumulate an old instruction across the direct
        // control branch; apply the same configured acceleration limit per wheel.
        for (int wheel = 0; wheel < 2; ++wheel) {
            const double delta = wheel_speed_[wheel] - current_speed[wheel];
            const double max_step = wheel_accel * seconds_since_last_update;
            const double step = wheel_accel <= 0 ? delta :
                std::max(-max_step, std::min(max_step, delta));
            wheel_speed_instr_[wheel] = current_speed[wheel] + step;
            joints_[wheel]->SetParam("vel", 0, wheel_speed_instr_[wheel] / (wheel_diameter_ / 2.0));
        }
'''
Path("/tmp/diffdrive_candidate.cpp").write_text(text[:start] + replacement + text[end:], encoding="utf-8")
