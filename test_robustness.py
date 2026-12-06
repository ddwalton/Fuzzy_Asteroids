
import unittest
import numpy as np

from ast_destroyer import AstDestroyer, _wrap_angle, _images


class TestControllerRobustness(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.controller = AstDestroyer()

    def test_angle_wrapping(self):
        self.assertAlmostEqual(_wrap_angle(0), 0)
        self.assertAlmostEqual(_wrap_angle(2 * np.pi), 0)
        self.assertAlmostEqual(_wrap_angle(3 * np.pi / 2), -np.pi / 2)

    def test_asteroid_wrap_images(self):
        A = np.array([[990.0, 400.0]])
        V = np.array([[0.0, 0.0]])
        R = np.array([20.0])

        positions, velocities, radii, indices = _images(
            A, V, R, 1000, 800
        )

        wrapped = np.any(
            np.all(np.isclose(positions, [-10, 400]), axis=1)
        )

        self.assertTrue(wrapped)

    def test_no_asteroids(self):
        game_state = {
            "asteroids": [],
            "bullets": [],
            "mines": [],
            "ships": []
        }

        result = self.controller.actions({}, game_state)
        self.assertEqual(result, (0.0, 0.0, False, False))

    def test_no_bullets(self):
        A = np.array([[500.0, 400.0]])
        V = np.array([[0.0, 0.0]])
        R = np.array([20.0])

        doom = self.controller._doom_times(
            [], A, V, R, 1, 1000, 800
        )

        self.assertTrue(np.isinf(doom).all())

    def test_future_wrap_collision(self):
        size = np.array([1000.0, 800.0])

        plan = self.controller._plan(
            s=np.array([100.0, 400.0]),
            heading=0.0,
            speed=0.0,
            A=np.array([[590.0, 400.0]]),
            V=np.array([[600.0, 0.0]]),
            R=np.array([20.0]),
            mine_raw=[],
            opps=[],
            respawn_left=0.0,
            size=size,
            half=size / 2,
            ship_r=15.0,
            max_thrust=100.0,
            max_turn=180.0,
            max_speed=200.0,
            drag=0.0,
            aim_turn=0.0
        )

        self.assertLess(
            plan["ttc_coast"],
            1.0,
            "Planner missed an approaching wrapped asteroid"
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
