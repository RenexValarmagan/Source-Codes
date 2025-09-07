-- 1) Create database
CREATE DATABASE IF NOT EXISTS course_feedback
  DEFAULT CHARACTER SET utf8mb4
  DEFAULT COLLATE utf8mb4_unicode_ci;

-- 2) Create dedicated DB user (change password!)
CREATE USER IF NOT EXISTS 'cf_user'@'%' IDENTIFIED BY 'Str0ngPass!';

-- 3) Grant privileges
GRANT ALL PRIVILEGES ON course_feedback.* TO 'cf_user'@'%';
FLUSH PRIVILEGES;


