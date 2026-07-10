import time


def run_time(func):
    """
    一个统计函数运行时间的装饰器
    """

    def wrapper(*args, **kwargs):
        start = time.perf_counter()  # 记录开始时间
        result = func(*args, **kwargs)  # 调用原始函数
        end = time.perf_counter()  # 记录结束时间
        print(f"{func.__name__} 函数的运行时间是: {end - start:.6f} 秒。")
        return result

    return wrapper


@run_time
def func1():
    time.sleep(1)
    print("Func1 is running.")


class RunTimer:
    def __init__(self, name=""):
        self.name = name

    def __enter__(self):
        self.start_time = time.time()
        if self.name:
            print(f"[{self.name}] Starting...")
        return self  # 可以返回任意值，通常返回自己

    def __exit__(self, exc_type, exc_val, exc_tb):
        elapsed = time.time() - self.start_time
        if self.name:
            print(f"[{self.name}] Elapsed time: {elapsed:.4f} seconds")
        else:
            print(f"Elapsed time: {elapsed:.4f} seconds")


if __name__ == '__main__':
    with RunTimer():
        time.sleep(1)
        func1()
