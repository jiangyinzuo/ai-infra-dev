pdb的断点只能打在主线程，异步临时改同步：
```
!from concurrent.futures import Future
!def _sync_submit(fn, *a, **kw): f = Future(); f.set_result(fn(*a, **kw)); return f
!self.executor.submit = _sync_submit
```

```python
!(lambda _p: (lambda _o: None if getattr(_o, '_qn', False) else (setattr(_p.Pdb, 'format_stack_entry', (lambda s, fl, lp=': ': _o(s, fl, lp).replace(f'){fl[0].f_code.co_name}()', f'){fl[0].f_code.co_qualname}()', 1) if getattr(fl[0].f_code, 'co_qualname', '') else _o(s, fl, lp))), setattr(_p.Pdb.format_stack_entry, '_qn', True)) and None)(_p.Pdb.format_stack_entry))(__import__('pdb'))
```
