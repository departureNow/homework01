## VBD 模式布料-平台接触消失修复说明

目标文件：`newton/examples/cloth/example_cloth_franka.py`

你给的版本里，`vbd_only` 分支将：

```python
self.vbd_contact_margin = min(self.vbd_contact_margin, 0.16)
```

这会把 VBD 的软接触搜索壳层压得过薄，导致桌面接触容易掉光（soft contact 变少甚至消失）。

---

### 建议修复（最小改动）

1. **为 `vbd_only` 设稳定下限**（粒径/接触 margin/阻尼与摩擦）  
2. **移除 `min(..., 0.16)` 逻辑，改为 `max(...)` 下限保护**  
3. **table stabilizer 不只用于 XPBD，也用于 VBD**（缓解接触抖动和瞬时掉接触）

可直接参考同目录的补丁文件：

- `fix_vbd_mode_table_contact.diff`

---

### 关键代码变更点（摘要）

- 在参数初始化处增加（cm）：
  - `self.vbd_only_particle_radius_cm = 0.30`
  - `self.vbd_only_contact_margin_cm = 0.36`
  - `self.vbd_only_soft_contact_ke = 4.0e3`
  - `self.vbd_only_soft_contact_kd = 8.0e-2`
  - `self.vbd_only_self_contact_friction = 0.25`

- 在 `if self.solver_mode == "vbd_only":` 中确保：
  - `cloth_particle_radius >= 0.30`
  - `cloth_body_contact_margin >= 0.36`
  - `soft_contact_ke/kd` 不低于上述下限
  - `self_contact_friction` 不低于 0.25

- pipeline margin 处改为：
  - `self.vbd_contact_margin = max(self.vbd_contact_margin, self.vbd_only_contact_margin_cm)`

- stabilize 条件改为：
  - `self.current_frame_solver_name in ("xpbd", "vbd")`

