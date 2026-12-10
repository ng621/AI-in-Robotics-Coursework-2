import os
from glob import glob

from setuptools import find_packages, setup

package_name = 'pde3802_pose'

setup(
    name=package_name,
    version='1.0.0',
    # Finds pde3802_pose and its sub-folders (e.g. pde3802_pose.colour)
    packages=find_packages(exclude=['test']),
    # Install launch, config (calibration + object settings) and RViz files
    # into share/ so the node can find them with get_package_share_directory().
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
        (os.path.join('share', package_name, 'config'),
         glob('config/*.yaml') + glob('config/*.npz')),
        (os.path.join('share', package_name, 'rviz'), glob('rviz/*.rviz')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='PDE3802 Group',
    maintainer_email='NG621@live.mdx.ac.uk',
    description='3D pose estimation of 5 objects with one TF frame each, shown in RViz.',
    license='MIT',
    entry_points={
        'console_scripts': [
            # Main node (written in Step 5): ros2 run pde3802_pose pose_node
            'pose_node = pde3802_pose.pose_node:main',
        ],
    },
)
