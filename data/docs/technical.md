# Technical Support Guide
- **Password Reset:** Click "Forgot Password" on the login page. The reset link expires in 30 minutes.
- **API 500 Error:** Check our status page first. If the issue persists, retry with exponential backoff and include the request_id when contacting support.
- **Login Lockout:** Accounts are temporarily locked for 15 minutes after 5 consecutive failed login attempts.
