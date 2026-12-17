-- sudo mkdir /var/lib/booking/booking.db && chmod 777 /var/lib/booking/booking.db
-- sqlite3 /var/lib/booking/booking.db < booking-ddl.sql
-- 1. 底层表（注意用 IS 而不是 =，这样非法时间导致 strftime 返回 NULL 时也会被 CHECK 拦住）
CREATE TABLE IF NOT EXISTS booking (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    username   TEXT NOT NULL,
    start_time TEXT NOT NULL CHECK (start_time IS strftime('%Y-%m-%d %H:%M', start_time)),
    end_time   TEXT NOT NULL CHECK (end_time   IS strftime('%Y-%m-%d %H:%M', end_time)),
    CHECK (end_time > start_time)
);

-- 2. 自动清理过期记录
CREATE TRIGGER IF NOT EXISTS cleanup_expired
AFTER INSERT ON booking
BEGIN
    DELETE FROM booking
    WHERE end_time <= strftime('%Y-%m-%d %H:%M', 'now', 'localtime');
END;

-- 3. 对外视图：查询时自动只看未过期记录，且按开始时间排好序
CREATE VIEW IF NOT EXISTS bookings AS
SELECT id, username, start_time, end_time
FROM booking
WHERE end_time > strftime('%Y-%m-%d %H:%M', 'now', 'localtime')
ORDER BY start_time ASC;

-- 4. 插入触发器：自动把 HH:MM 补全为 24 小时内的 YYYY-MM-DD HH:MM
CREATE TRIGGER IF NOT EXISTS bookings_insert
INSTEAD OF INSERT ON bookings
BEGIN
    INSERT INTO booking (username, start_time, end_time)
    SELECT
        NEW.username,
        CASE WHEN e1 <= now_str THEN strftime('%Y-%m-%d %H:%M', s1, '+1 day') ELSE s1 END,
        CASE WHEN e1 <= now_str THEN strftime('%Y-%m-%d %H:%M', e1, '+1 day') ELSE e1 END
    FROM (
        SELECT
            strftime('%Y-%m-%d', 'now', 'localtime') || ' ' || NEW.start_time AS s1,
            CASE
                WHEN NEW.end_time <= NEW.start_time
                  THEN strftime('%Y-%m-%d', 'now', 'localtime', '+1 day') || ' ' || NEW.end_time
                ELSE
                  strftime('%Y-%m-%d', 'now', 'localtime') || ' ' || NEW.end_time
            END AS e1,
            strftime('%Y-%m-%d %H:%M', 'now', 'localtime') AS now_str
    );
END;

-- 5. 更新触发器：只改 username 时保留原日期；改时间时重新补全日期
CREATE TRIGGER IF NOT EXISTS bookings_update
INSTEAD OF UPDATE ON bookings
BEGIN
    UPDATE booking
    SET
        username   = NEW.username,
        start_time = CASE
            WHEN NEW.start_time = OLD.start_time AND NEW.end_time = OLD.end_time THEN OLD.start_time
            WHEN t.e1 <= t.now_str THEN strftime('%Y-%m-%d %H:%M', t.s1, '+1 day')
            ELSE t.s1
        END,
        end_time   = CASE
            WHEN NEW.start_time = OLD.start_time AND NEW.end_time = OLD.end_time THEN OLD.end_time
            WHEN t.e1 <= t.now_str THEN strftime('%Y-%m-%d %H:%M', t.e1, '+1 day')
            ELSE t.e1
        END
    FROM (
        SELECT
            strftime('%Y-%m-%d', 'now', 'localtime') || ' ' || substr(NEW.start_time, -5) AS s1,
            CASE
                WHEN substr(NEW.end_time, -5) <= substr(NEW.start_time, -5)
                  THEN strftime('%Y-%m-%d', 'now', 'localtime', '+1 day') || ' ' || substr(NEW.end_time, -5)
                ELSE
                  strftime('%Y-%m-%d', 'now', 'localtime') || ' ' || substr(NEW.end_time, -5)
            END AS e1,
            strftime('%Y-%m-%d %H:%M', 'now', 'localtime') AS now_str
    ) AS t
    WHERE booking.id = OLD.id;
END;

-- 6. 删除触发器
CREATE TRIGGER IF NOT EXISTS bookings_delete
INSTEAD OF DELETE ON bookings
BEGIN
    DELETE FROM booking WHERE id = OLD.id;
END;
