pdb的断点只能打在主线程，异步临时改同步：
```
!from concurrent.futures import Future
!def _sync_submit(fn, *a, **kw): f = Future(); f.set_result(fn(*a, **kw)); return f
!self.executor.submit = _sync_submit
```
