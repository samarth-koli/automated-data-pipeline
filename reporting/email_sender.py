"""
reporting/email_sender.py
--------------------------
Sends automated email reports with PDF attachment via SMTP (Gmail).
Triggered as the final step of the pipeline when send_email=true in config.
"""

import os
import logging
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.mime.application import MIMEApplication
from pathlib import Path
from typing import Optional

logger = logging.getLogger("reporting.email_sender")


def send_report_email(
    report_path: str,
    run_date: str,
    sender: Optional[str] = None,
    password: Optional[str] = None,
    receiver: Optional[str] = None,
    smtp_host: str = "smtp.gmail.com",
    smtp_port: int = 587,
) -> bool:
    """
    Send the generated PDF report via email.
    Credentials read from env vars if not passed directly.
    Returns True on success, False on failure.
    """
    sender = sender or os.getenv("EMAIL_SENDER", "")
    password = password or os.getenv("EMAIL_PASSWORD", "")
    receiver = receiver or os.getenv("EMAIL_RECEIVER", "")

    if not all([sender, password, receiver]):
        logger.warning("Email credentials not configured — skipping email dispatch")
        return False

    if not Path(report_path).exists():
        logger.error(f"Report file not found: {report_path}")
        return False

    subject = f"StockSense Financial Report — {run_date}"
    body = f"""
Hello,

Please find attached the automated financial pipeline report for {run_date}.

This report includes:
- KPI metrics for all tracked assets (stocks, crypto, indices)
- Data quality summary from the pipeline run
- AI-generated market insights and risk alerts

This report was generated automatically by the StockSense Data Pipeline.

Regards,
StockSense Pipeline
    """.strip()

    msg = MIMEMultipart()
    msg["From"] = sender
    msg["To"] = receiver
    msg["Subject"] = subject
    msg.attach(MIMEText(body, "plain"))

    with open(report_path, "rb") as f:
        attachment = MIMEApplication(f.read(), _subtype="pdf")
        attachment.add_header(
            "Content-Disposition",
            "attachment",
            filename=Path(report_path).name,
        )
        msg.attach(attachment)

    try:
        with smtplib.SMTP(smtp_host, smtp_port) as server:
            server.starttls()
            server.login(sender, password)
            server.sendmail(sender, receiver, msg.as_string())
        logger.info(f"Report emailed successfully to {receiver}")
        return True
    except Exception as e:
        logger.error(f"Failed to send email: {e}")
        return False
