-- 新增（只需传 HH:MM）
INSERT INTO booking (username, start_time, end_time) VALUES ('alice', '21:00', '23:00');
INSERT INTO booking (username, start_time, end_time) VALUES ('bob',   '23:00', '02:00');
INSERT INTO booking (username, start_time, end_time) VALUES ('carol', '09:00', '11:00');

-- 查询所有有效预约（已按时间排序，已过滤过期）
SELECT * FROM booking;

-- 修改时间（只需传 HH:MM）
UPDATE booking SET start_time = '22:30', end_time = '00:30' WHERE id = 1;

-- 取消预约
DELETE FROM booking WHERE id = 2;

-- echo "=== 3-51 ===" && ssh -q 195.161.3.51 "sqlite3 -box /var/lib/booking/booking.db 'SELECT * FROM booking;'"
-- echo "=== 4-52 ===" && ssh -q 195.161.4.52 "sqlite3 -box /var/lib/booking/booking.db 'SELECT * FROM booking;'"

```bash
ssh -q 195.161.3.51 'sqlite3 /var/lib/booking/booking.db' <<'EOF'
INSERT INTO bookings (username, start_time, end_time)
VALUES ('jiangyinzuo', '05:00', '06:00');
EOF
```
