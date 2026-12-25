# Warm each worker's graphics one at a time, so they don't fight over the macOS shader cache.
import sys; sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parent.parent))
from concurrent.futures import ProcessPoolExecutor; import multiprocessing as mp
def warm(lock):
    with lock:
        import mujoco, eyes
        m=mujoco.MjModel.from_xml_string('<mujoco><visual><global offwidth="640" offheight="480"/></visual><worldbody><geom size="1"/></worldbody></mujoco>'); d=mujoco.MjData(m); mujoco.mj_forward(m,d)
        r=mujoco.Renderer(m,480,640); r.update_scene(d); r.render(); r.enable_depth_rendering(); r.update_scene(d); r.render(); r.close()
def Pool(n): return ProcessPoolExecutor(n,initializer=warm,initargs=(mp.get_context("spawn").Lock(),),mp_context=mp.get_context("spawn"))
