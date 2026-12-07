namespace DuplitreeBA
{
    using System;
    using System.Drawing;
    using System.Windows.Forms;

    /// <summary>
    /// Progress page (full and passive UI) that turns into the result page
    /// when the operation finishes: success, failure (with a link to the
    /// bundle log), or a user cancellation.
    /// </summary>
    public class ProgressForm : Form
    {
        readonly DuplitreeBA ba;
        readonly ProgressBar bar;
        readonly Label status;
        readonly Label resultMessage;
        readonly LinkLabel logLink;
        readonly Button okButton;
        bool resultShown;

        public ProgressForm(DuplitreeBA ba, bool passive)
        {
            this.ba = ba;
            this.Passive = passive;
            this.Text = "Duplitree Setup";
            this.FormBorderStyle = FormBorderStyle.FixedDialog;
            this.MaximizeBox = false;
            this.MinimizeBox = false;
            this.ShowInTaskbar = true;
            this.StartPosition = FormStartPosition.CenterScreen;
            this.Font = new Font("Segoe UI", 9F);
            this.ClientSize = new Size(460, 190);
            try
            {
                this.Icon = Icon.ExtractAssociatedIcon(Application.ExecutablePath);
            }
            catch (Exception)
            {
                // No icon; cosmetic only.
            }

            Label title = new Label
            {
                Text = "Duplitree",
                Font = new Font("Segoe UI", 14F, FontStyle.Bold),
                AutoSize = true,
                Location = new Point(24, 20),
            };

            this.status = new Label
            {
                Text = "Working on Duplitree…",
                AutoSize = true,
                Location = new Point(26, 56),
            };

            this.bar = new ProgressBar
            {
                Location = new Point(26, 84),
                Size = new Size(404, 20),
                Maximum = 100,
            };

            this.resultMessage = new Label
            {
                Text = string.Empty,
                AutoSize = false,
                Size = new Size(414, 48),
                Location = new Point(24, 56),
                Visible = false,
            };

            this.logLink = new LinkLabel
            {
                Text = "View the installation log",
                AutoSize = true,
                Location = new Point(26, 108),
                Visible = false,
            };
            this.logLink.LinkClicked += (s, e) => this.OpenLog();

            this.okButton = new Button
            {
                Text = "OK",
                Size = new Size(85, 28),
                Location = new Point(351, 142),
                // Hidden while work runs: only the result page offers OK, so
                // the BA cannot be closed mid-install.
                Visible = false,
            };
            this.okButton.Click += (s, e) => this.ba.ExitApplication();

            this.Controls.Add(title);
            this.Controls.Add(this.status);
            this.Controls.Add(this.bar);
            this.Controls.Add(this.resultMessage);
            this.Controls.Add(this.logLink);
            this.Controls.Add(this.okButton);

            this.FormClosing += (s, e) =>
            {
                if (this.resultShown || this.ba.Exiting)
                {
                    this.ba.ExitApplication();
                }
                else
                {
                    e.Cancel = true;
                    this.ba.Cancel();
                }
            };
        }

        public bool Passive { get; }

        public void BeginWork(bool install)
        {
            this.resultShown = false;
            this.resultMessage.Visible = false;
            this.logLink.Visible = false;
            this.okButton.Visible = false;
            this.status.Visible = true;
            this.bar.Visible = true;
            this.bar.Value = 0;
            this.status.Text = install ? "Installing Duplitree…" : "Removing Duplitree…";
        }

        public void ReportProgress(int percent)
        {
            if (percent < 0)
            {
                percent = 0;
            }
            else if (percent > 100)
            {
                percent = 100;
            }

            this.bar.Value = percent;
        }

        public void ShowResult(bool install, int result)
        {
            this.resultShown = true;
            this.bar.Visible = false;
            this.status.Visible = false;
            // Full UI: the user dismisses the result with OK; passive keeps
            // the window button-free (the BA exits on its own).
            this.okButton.Visible = !this.Passive;

            string message;
            if (result == DuplitreeBA.Win32Cancelled)
            {
                message = "The operation was cancelled.";
            }
            else if (result == DuplitreeBA.Win32RebootRequired)
            {
                message = "The operation completed, but the computer must be restarted to finish it.";
            }
            else if (result >= 0)
            {
                message = install
                    ? "The installation of Duplitree completed successfully."
                    : "Duplitree was removed from this computer.";
            }
            else
            {
                message = "The operation did not complete. Check the log for details.";
            }

            this.resultMessage.Text = message;
            this.resultMessage.Visible = true;

            string log = this.ba.Engine.GetVariableString("WixBundleLog") ?? string.Empty;
            if (result < 0 && result != DuplitreeBA.Win32Cancelled && log.Length > 0)
            {
                this.logLink.Visible = true;
                this.logLink.Tag = log;
            }
        }

        void OpenLog()
        {
            string log = (string)this.logLink.Tag;
            if (log == null)
            {
                return;
            }

            try
            {
                System.Diagnostics.Process.Start(new System.Diagnostics.ProcessStartInfo(log) { UseShellExecute = true });
            }
            catch (Exception)
            {
                // Log gone or unopenable; ignore.
            }
        }
    }
}
