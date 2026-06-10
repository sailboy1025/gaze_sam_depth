from glob import glob
import os

from setuptools import find_packages, setup

package_name = 'gaze_sam_depth'


def package_files(directory):
    return [f for f in glob(os.path.join(directory, '**', '*'), recursive=True) if os.path.isfile(f)]

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/assets/checkpoints', package_files('assets/checkpoints')),
        ('share/' + package_name + '/assets/configs', package_files('assets/configs')),
        ('share/' + package_name + '/assets/videos', package_files('assets/videos')),
        ('share/' + package_name + '/launch', package_files('launch')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='sai',
    maintainer_email='sxj749@case.edu',
    description='ROS2 package that reads the current depth at a gaze pixel.',
    license='Apache-2.0',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'depth_finder = gaze_sam_depth.depth_finder:main',
            'gaze_sam_seg = gaze_sam_depth.gaze_sam_seg:main',
            'sam_test = gaze_sam_depth.sam_test:main',
            'object_localization = gaze_sam_depth.object_localization:main',
            'gaze_compensation = gaze_sam_depth.gaze_compensation:main',
            'gc_potential_field = gaze_sam_depth.gc_potential_field:main',
            'delay_node = gaze_sam_depth.delay_node:main',
        ],
    },
)
