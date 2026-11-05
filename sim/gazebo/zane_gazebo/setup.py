import os

from setuptools import setup

package_name = 'zane_gazebo'


def tree(folder):
    """data_files entries installing ``folder`` under share/zane_gazebo."""
    entries = {}
    for root, _, files in os.walk(folder):
        if files:
            entries[os.path.join('share', package_name, root)] = [
                os.path.join(root, name) for name in files]
    return list(entries.items())


setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ] + tree('launch') + tree('config') + tree('models') + tree('worlds')
      + tree('hw'),
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='zane',
    maintainer_email='zane@todo.todo',
    description='Gazebo simulation of the Zane rover running its real code',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'esc_sim = zane_gazebo.esc_sim:main',
            'mpu6050_sim = zane_gazebo.mpu6050_sim:main',
            'rplidar_sim = zane_gazebo.rplidar_sim:main',
            'hazard_oracle = zane_gazebo.hazard_oracle:main',
            'run_monitor = zane_gazebo.run_monitor:main',
            'wait_ready = zane_gazebo.wait_ready:main',
        ],
    },
)
