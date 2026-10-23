"""The planner, the node's parameters and the yaml must agree on every value.

Written after two floor runs were spent chasing behaviour that had already
been "fixed": reverse_speed was lowered in PlannerConfig, while the node's
hand-written parameter list and rover_params.yaml both still carried the old
number, and the yaml wins. The rover went on reversing hard and the code said
otherwise. Three copies of every default is two too many.
"""
import ast
import os

import pytest
import yaml

from rover_obstacle_avoidance.local_planner import PlannerConfig

HERE = os.path.dirname(__file__)
NODE = os.path.join(HERE, '..', 'rover_obstacle_avoidance',
                    'lidar_navigator_node.py')
CONFIG = os.path.join(HERE, '..', 'config', 'rover_params.yaml')


def node_parameters():
    """Read the node's exposed parameters without importing ROS."""
    tree = ast.parse(open(NODE).read())
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        names = [t.id for t in node.targets if isinstance(t, ast.Name)]
        if '_PLANNER_PARAMS' in names:
            return node
    raise AssertionError('_PLANNER_PARAMS not found in the node')


def navigator_settings():
    """The lidar_navigator section of the shipped configuration."""
    return yaml.safe_load(open(CONFIG))['lidar_navigator']['ros__parameters']


def test_the_node_derives_its_defaults_from_the_planner():
    """Not a hand-written list, which is what drifted."""
    source = ast.unparse(node_parameters())
    assert '_CONFIG_DEFAULTS' in source, (
        'the node should build its parameter list from a PlannerConfig '
        'instance, so the two cannot disagree')


def test_every_planner_setting_is_tunable():
    config = PlannerConfig()
    scalars = {name for name, value in vars(config).items()
               if not name.startswith('_')
               and not isinstance(value, (tuple, list))}
    source = ast.unparse(node_parameters())
    assert 'vars(_CONFIG_DEFAULTS)' in source, (
        'the node must enumerate PlannerConfig, or new settings will silently '
        'not be exposed')
    assert scalars, 'PlannerConfig has no scalar settings?'


def test_the_shipped_config_matches_the_planner_defaults():
    """Anything set in the yaml must be what the planner would have chosen.

    A value may legitimately be tuned away from the default, but then it has
    to be a deliberate, visible decision -- not a stale copy. If this fails,
    either update the yaml or delete the line and let the default show.
    """
    config = PlannerConfig()
    drifted = []
    for name, value in navigator_settings().items():
        if not hasattr(config, name):
            continue
        default = getattr(config, name)
        if isinstance(default, (tuple, list)):
            continue
        if isinstance(default, bool):
            if bool(value) != default:
                drifted.append((name, value, default))
        elif isinstance(default, str):
            if str(value) != default:
                drifted.append((name, value, default))
        elif abs(float(value) - float(default)) > 1e-9:
            drifted.append((name, value, default))
    assert not drifted, 'rover_params.yaml disagrees with PlannerConfig: ' + \
        '; '.join(f'{n}: yaml={v} planner={d}' for n, v, d in drifted)


@pytest.mark.parametrize('name', ['arc_radii'])
def test_list_settings_are_declared_explicitly(name):
    """Lists cannot be derived the same way, so they must be declared."""
    source = open(NODE).read()
    assert f"declare_parameter('{name}'" in source


def test_reverse_is_gentler_than_cruising():
    """The one that bit: reverse must not drive the ESC harder than forward.

    Reverse is normalised against max_reverse_linear while forward uses
    max_linear, so equal-looking numbers are not equal efforts. Compare the
    fractions of each band actually demanded.
    """
    config = PlannerConfig()
    max_linear, max_reverse = 0.25, 0.10      # as shipped to the motor driver
    forward_demand = config.forward_speed / max_linear
    reverse_demand = config.reverse_speed / max_reverse
    assert reverse_demand < forward_demand, (
        f'reverse asks for {reverse_demand:.0%} of its band while forward asks '
        f'for {forward_demand:.0%} of its own -- reverse would be the harder '
        f'push')
