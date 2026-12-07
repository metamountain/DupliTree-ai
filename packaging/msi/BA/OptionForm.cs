namespace DuplitreeBA
{
    using System;
    using System.Drawing;
    using System.Windows.Forms;
    using WixToolset.BootstrapperApplicationApi;

    /// <summary>
    /// Full-UI options page: Everything opt-in checkbox (install action) or a
    /// remove confirmation (uninstall action). Shown after detection completes.
    /// </summary>
    public class OptionForm : Form
    {
        readonly DuplitreeBA ba;
        readonly CheckBox everythingCheck;
        readonly Label everythingPresentLabel;
        readonly Label removeConfirmLabel;
        readonly Label version;
        readonly LinkLabel licenseLink;
        readonly Button primaryButton;
        readonly Label title;
        bool proceeding;

        public OptionForm(DuplitreeBA ba)
        {
            this.ba = ba;
            this.Text = "Duplitree Setup";
            this.FormBorderStyle = FormBorderStyle.FixedDialog;
            this.MaximizeBox = false;
            this.MinimizeBox = false;
            this.ShowInTaskbar = true;
            this.StartPosition = FormStartPosition.CenterScreen;
            this.Font = new Font("Segoe UI", 9F);
            this.ClientSize = new Size(460, 230);
            try
            {
                this.Icon = Icon.ExtractAssociatedIcon(Application.ExecutablePath);
            }
            catch (Exception)
            {
                // No icon; cosmetic only.
            }

            this.title = new Label
            {
                Text = "Duplitree",
                Font = new Font("Segoe UI", 14F, FontStyle.Bold),
                AutoSize = true,
                Location = new Point(24, 20),
            };
            this.version = new Label
            {
                Text = string.Empty, // filled in SetEverythingState once detection knows the version
                AutoSize = true,
                Location = new Point(26, 52),
                ForeColor = SystemColors.GrayText,
            };

            this.everythingCheck = new CheckBox
            {
                Text = "Also install Everything (recommended, free, by voidtools)",
                AutoSize = true,
                Location = new Point(32, 100),
            };
            this.everythingCheck.Click += (s, e) => ba.SetInstallEverything(this.everythingCheck.Checked);

            this.licenseLink = new LinkLabel
            {
                Text = "Everything license (MIT) by voidtools",
                AutoSize = true,
                Location = new Point(46, 128),
            };
            this.licenseLink.LinkClicked += (s, e) => DuplitreeBA.OpenUrl(DuplitreeBA.LicenseUrl);

            this.everythingPresentLabel = new Label
            {
                Text = "Everything is already installed on this computer.",
                AutoSize = true,
                Location = new Point(32, 100),
                ForeColor = SystemColors.GrayText,
                Visible = false,
            };

            this.removeConfirmLabel = new Label
            {
                Text = "Remove Duplitree and anything the previous Duplitree setup installed"
                       + " (including Everything, if that setup installed it)?",
                AutoSize = false,
                Size = new Size(404, 40),
                Location = new Point(32, 100),
                ForeColor = SystemColors.GrayText,
                Visible = false,
            };

            Button cancel = new Button
            {
                Text = "Cancel",
                Size = new Size(85, 28),
                Location = new Point(351, 186),
            };
            cancel.Click += (s, e) => this.ba.Cancel();

            this.primaryButton = new Button
            {
                Text = "Install",
                Size = new Size(85, 28),
                Location = new Point(256, 186),
            };
            this.primaryButton.Click += (s, e) => this.OnPrimaryClicked();

            this.Controls.Add(this.title);
            this.Controls.Add(this.version);
            this.Controls.Add(this.everythingCheck);
            this.Controls.Add(this.licenseLink);
            this.Controls.Add(this.everythingPresentLabel);
            this.Controls.Add(this.removeConfirmLabel);
            this.Controls.Add(this.primaryButton);
            this.Controls.Add(cancel);

            // Closing the window with X (without Install/Remove) must not leave
            // a zombie BA process behind: cancel the flow like the Cancel button.
            this.FormClosing += (s, e) =>
            {
                if (!this.proceeding)
                {
                    this.ba.Cancel();
                }
            };
        }

        public void SetEverythingState(bool everythingPresent, bool installEverything)
        {
            string v = this.ba.Engine.GetVariableVersion("WixBundleVersion") ?? string.Empty;
            this.title.Text = v.Length > 0 ? "Duplitree " + v : "Duplitree";

            if (this.ba.Command.Action == LaunchAction.Uninstall)
            {
                this.everythingCheck.Visible = false;
                this.licenseLink.Visible = false;
                this.removeConfirmLabel.Visible = true;
                this.primaryButton.Text = "Remove";
                this.Text = "Remove Duplitree";
            }
            else if (everythingPresent)
            {
                this.everythingCheck.Visible = false;
                this.licenseLink.Visible = false;
                this.everythingPresentLabel.Visible = true;
            }
            else
            {
                this.everythingCheck.Checked = installEverything;
            }
        }

        void OnPrimaryClicked()
        {
            // The flow is proceeding now: a later window close (flow finished)
            // must not be treated as a user cancellation.
            this.proceeding = true;
            this.ba.SetInstallEverything(this.everythingCheck.Checked);
            this.ba.Plan();
        }
    }
}
