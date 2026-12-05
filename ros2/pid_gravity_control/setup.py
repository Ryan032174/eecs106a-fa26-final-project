from glob import glob

from setuptools import find_packages, setup

package_name = 'pid_gravity_control'

setup(
    name=package_name,
    version='0.2.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
        ('share/' + package_name + '/config', glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='ee106a',
    maintainer_email='ee106a@todo.todo',
    description='Runs ur7e_bench controllers (default PID + gravity) on the lab UR7e',
    license='MIT',
    extras_require={'test': ['pytest']},
    entry_points={
        'console_scripts': [
            'hardware_node = pid_gravity_control.hardware_node:main',
            'step_test = pid_gravity_control.step_test:main',
        ],
    },
)
