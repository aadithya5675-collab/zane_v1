#!/usr/bin/env python3
"""Module docstring."""
import sys
import threading
import time

import rclpy
from rclpy.node import Node
from std_msgs.msg import String


class TeleopNode(Node):
    """Docstring for TeleopNode."""

    def __init__(self):
        """Docstring for __init__."""
        super().__init__('rover_teleop')
        self.publisher = self.create_publisher(String, '/desired_cmd', 10)
        self.timer_thread = None

        self.get_logger().info('Rover Teleop Override Started.')
        print('\n--- ROVER TELEOP OVERRIDE ---')
        print('Enter commands to drive the rover. '
              'The Obstacle Avoidance node will ensure it is safe.')
        print('Commands: FORWARD, BACKWARD, LEFT, RIGHT, STOP')
        print('Usage: <COMMAND> [duration_in_seconds]')
        print("Example: 'FORWARD 3' (goes forward for 3 seconds then stops)")
        print("         'LEFT 1.5' (turns left for 1.5 seconds)")
        print("         'STOP' (stops immediately)")
        print('-----------------------------\n')

        # Start input thread
        self.input_thread = threading.Thread(target=self.input_loop)
        self.input_thread.daemon = True
        self.input_thread.start()

    def publish_cmd(self, cmd):
        """Docstring for publish_cmd."""
        msg = String()
        msg.data = cmd
        self.publisher.publish(msg)
        self.get_logger().info(f'Published desired command: {cmd}')

    def execute_timed_command(self, cmd, duration):
        """Docstring for execute_timed_command."""
        self.publish_cmd(cmd)
        time.sleep(duration)
        self.publish_cmd('STOP')

    def input_loop(self):
        """Docstring for input_loop."""
        while True:
            try:
                user_in = sys.stdin.readline().strip().upper()
                if not user_in:
                    continue

                parts = user_in.split()
                cmd = parts[0]

                if cmd not in ['FORWARD', 'BACKWARD', 'LEFT', 'RIGHT', 'STOP']:
                    print('Unknown command. Use FORWARD, LEFT, RIGHT, STOP '
                          'followed by optional seconds.')
                    continue

                if len(parts) > 1:
                    try:
                        duration = float(parts[1])
                        # run in a separate thread so we can still accept 'STOP' immediately
                        self.timer_thread = threading.Thread(
                            target=self.execute_timed_command, args=(cmd, duration))
                        self.timer_thread.daemon = True
                        self.timer_thread.start()
                    except ValueError:
                        print('Invalid duration.')
                else:
                    self.publish_cmd(cmd)
            except EOFError:
                break


def main(args=None):
    """Docstring for main."""
    rclpy.init(args=args)
    node = TeleopNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
