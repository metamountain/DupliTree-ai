namespace DuplitreeBA
{
    using System;
    using System.Diagnostics;
    using System.Windows.Forms;
    using Microsoft.Win32;
    using WixToolset.BootstrapperApplicationApi;

    /// <summary>
    /// Custom out-of-proc bootstrapper application for the Duplitree bundle:
    /// an options page (Everything opt-in checkbox), progress, and a result
    /// page. WiX v6 runs the BA in its own process; the Burn engine (another
    /// process) and this process talk over a pipe hosted by mbanative.dll
    /// (shipped as a sibling payload). The base class dispatches the engine
    /// events on the mbanative host thread while it runs the Run() override
    /// on a separate STA thread (verified against
    /// WixToolset.BootstrapperApplicationApi 6.0.2:
    /// BootstrapperApplication.OnStartup starts a "UIThread" STA thread that
    /// calls the Run() override). The forms and the uiAnchor are therefore
    /// created in Run(), on that STA thread, and RunOnUi marshals every UI
    /// operation from the event thread onto it.
    /// </summary>
    public class DuplitreeBA : BootstrapperApplication
    {
        internal const string InstallEverythingVariable = "INSTALL_EVERYTHING";
        internal const string EverythingRegistryPath = @"SOFTWARE\voidtools\Everything";
        internal const string LicenseUrl = "https://www.voidtools.com/License.txt";
        internal const int Win32Cancelled = 1223; // ERROR_CANCELLED
        internal const int Win32RebootRequired = 3010; // ERROR_REBOOT_REQUIRED
        internal const int Win32RebootInitiated = 1641; // ERROR_SUCCESS_REBOOT_INITIATED

        internal IBootstrapperCommand Command => this.command;
        internal IEngine Engine => this.engine;

        internal OptionForm OptionForm;
        internal ProgressForm ProgressForm;

        // Hidden handle-bearing control on the STA thread that owns the forms
        // (Run() runs on the STA thread the base class starts): RunOnUi
        // marshals UI work onto it.
        private Control uiAnchor;
        private IBootstrapperCommand command;
        private bool installAction;
        private bool everythingFromCommandLine;
        private bool everythingPresent;
        private bool exitInProgress;
        private bool applyActive;
        private volatile bool cancelRequested;
        private int plannedExecutions;
        private int result;

        protected override void OnCreate(CreateEventArgs args)
        {
            base.OnCreate(args);

            // Non-UI state only: the uiAnchor and the forms are created in
            // Run(), on the STA thread that pumps them (see the class doc),
            // before the first engine command is issued there.
            this.command = args.Command;
            this.installAction = args.Command.Action == LaunchAction.Install
                                  || args.Command.Action == LaunchAction.UpdateReplace;
            string commandLine = args.Command.CommandLine ?? string.Empty;
            this.everythingFromCommandLine =
                commandLine.IndexOf(InstallEverythingVariable, StringComparison.OrdinalIgnoreCase) >= 0;
        }

        /// <summary>
        /// Runs on the STA thread the base class starts in OnStartup: create
        /// the uiAnchor and the forms here (they live on the thread that
        /// pumps them, see the class doc), start detection as the message
        /// loop begins, then pump until the flow is finished (result page
        /// closed, quiet flow done, or the user cancelled - any thread can end
        /// the loop via Application.Exit), then quit the engine with the final
        /// exit code.
        /// </summary>
        protected override void Run()
        {
            this.Engine.Log(LogLevel.Verbose, "Running the Duplitree BA.");

            this.uiAnchor = new Control();
            this.uiAnchor.Width = 1;
            this.uiAnchor.Height = 1;
            var _ = this.uiAnchor.Handle; // force handle creation on this STA thread

            bool full = this.command.Display == Display.Full;
            bool passive = this.command.Display == Display.Passive;
            this.OptionForm = full ? new OptionForm(this) : null;
            this.ProgressForm = full || passive ? new ProgressForm(this, passive) : null;

            // Detection runs as the first posted delegate once the message
            // loop below pumps, so this thread is back in the loop (able to
            // answer the RunOnUi marshals the engine events request) by the
            // time the engine replies.
            this.uiAnchor.BeginInvoke(new Action(() => this.Engine.Detect()));

            Application.Run();

            int exitCode = this.result;
            if ((exitCode & 0xFFFF0000) == unchecked(0x80070000))
            {
                exitCode &= 0xFFFF; // return plain Win32 error, not HRESULT
            }

            this.Engine.Quit(exitCode);
        }

        internal int Result
        {
            get => this.result;
            set => this.result = value;
        }

        internal bool Exiting => this.exitInProgress;

        /// <summary>
        /// Runs `action` on the thread that owns the forms: directly when the
        /// caller is already there, via the anchor control's message queue
        /// when the call comes from another thread (Burn engine callbacks).
        /// </summary>
        internal void RunOnUi(Action action)
        {
            Control anchor = this.uiAnchor;
            if (anchor == null || !anchor.InvokeRequired)
            {
                action();
                return;
            }

            anchor.Invoke(new Action(action));
        }

        internal T RunOnUi<T>(Func<T> action)
        {
            Control anchor = this.uiAnchor;
            if (anchor == null || !anchor.InvokeRequired)
            {
                return action();
            }

            return (T)anchor.Invoke(new Func<T>(action));
        }

        /// <summary>
        /// Everything is detected by the BA itself: v6 has no declarative
        /// registry search for bundles. The official installer writes
        /// HKLM\SOFTWARE\voidtools\Everything; a portable -install (which this
        /// bundle uses) may not, so the probe also checks the install
        /// directory this bundle uses.
        /// </summary>
        internal bool EverythingPresent
        {
            get
            {
                if (!this.everythingPresent)
                {
                    this.everythingPresent = ProbeEverything();
                }

                return this.everythingPresent;
            }
        }

        static bool ProbeEverything()
        {
            using (RegistryKey hive = RegistryKey.OpenBaseKey(RegistryHive.LocalMachine, RegistryView.Registry64))
            using (RegistryKey key = hive.OpenSubKey(EverythingRegistryPath))
            {
                if (key != null)
                {
                    return true;
                }
            }

            string dir = System.IO.Path.Combine(
                Environment.GetFolderPath(Environment.SpecialFolder.ProgramFiles), "Everything");
            return System.IO.File.Exists(System.IO.Path.Combine(dir, "Everything.exe"));
        }

        protected override void OnDetectComplete(DetectCompleteEventArgs args)
        {
            base.OnDetectComplete(args);

            if (args.Status < 0)
            {
                // Detection failed: surface the original error, do not plan.
                this.Result = args.Status;
                this.Finish();
                return;
            }

            // Burn treats any non-empty string variable as true in a
            // condition, so normalize to exactly "1"/"0" before the plan.
            // If Everything is already installed, clear the variable unless
            // the caller forced it on the command line.
            bool selected = this.InstallEverythingSelected();
            if (this.EverythingPresent && !this.everythingFromCommandLine)
            {
                selected = false;
            }

            this.Engine.SetVariableString(InstallEverythingVariable, selected ? "1" : "0", false);

            if (this.OptionForm != null)
            {
                // Full UI: wait for the user on the options page.
                bool present = this.EverythingPresent;
                this.RunOnUi(() =>
                {
                    this.OptionForm.SetEverythingState(present, selected);
                    this.OptionForm.Show();
                });
            }
            else
            {
                // Quiet and passive flows plan automatically after detection.
                this.Plan();
            }
        }

        internal bool InstallEverythingSelected()
        {
            string value = (this.Engine.GetVariableString(InstallEverythingVariable) ?? string.Empty).Trim();
            return string.Equals(value, "1", StringComparison.OrdinalIgnoreCase)
                   || string.Equals(value, "yes", StringComparison.OrdinalIgnoreCase)
                   || string.Equals(value, "true", StringComparison.OrdinalIgnoreCase);
        }

        internal void SetInstallEverything(bool value)
        {
            if (!this.everythingFromCommandLine)
            {
                this.Engine.SetVariableString(InstallEverythingVariable, value ? "1" : "0", false);
            }
        }

        internal void Plan()
        {
            this.RunOnUi(() =>
            {
                if (this.OptionForm != null)
                {
                    this.OptionForm.Hide();
                }

                if (this.ProgressForm != null)
                {
                    this.ProgressForm.Show();
                }
            });

            this.plannedExecutions = 0;
            this.Engine.Plan(this.Command.Action);
        }

        internal void Cancel()
        {
            if (this.applyActive)
            {
                // Apply is running: record the cancellation and let Burn stop
                // through its cancellable progress callbacks; the BA keeps the
                // window alive and finishes in OnApplyComplete. Exiting now
                // would kill the BA while the engine still owns the transaction.
                this.cancelRequested = true;
                return;
            }

            // No work in flight (options page, quiet flow): plain cancel.
            this.Result = Win32Cancelled;
            this.ExitApplication();
        }

        protected override void OnPlannedPackage(PlannedPackageEventArgs args)
        {
            base.OnPlannedPackage(args);

            if (args.Execute != ActionState.None)
            {
                this.plannedExecutions++;
            }
        }

        protected override void OnPlanComplete(PlanCompleteEventArgs args)
        {
            base.OnPlanComplete(args);

            if (args.Status < 0)
            {
                this.Result = args.Status;
                this.Finish();
            }
            else if (this.plannedExecutions == 0)
            {
                // Nothing to do (e.g. already installed); the engine runs no
                // execute phase, so finish from the plan result instead.
                this.Result = 0;
                this.Finish();
            }
            else
            {
                // Begin the apply phase (without this the engine plans and
                // then waits forever). Burn runs it on its own thread and
                // streams progress events while it goes. The progress form's
                // window handle anchors that UI; quiet runs have no form and
                // pass IntPtr.Zero. Completion is reported in OnApplyComplete.
                IntPtr hwnd = IntPtr.Zero;
                if (this.ProgressForm != null)
                {
                    hwnd = this.RunOnUi(() => this.ProgressForm.Handle);
                }

                this.applyActive = true;
                this.Engine.Apply(hwnd);
            }
        }

        protected override void OnExecuteBegin(ExecuteBeginEventArgs args)
        {
            base.OnExecuteBegin(args);

            if (this.ProgressForm != null)
            {
                bool install = this.installAction;
                this.RunOnUi(() => this.ProgressForm.BeginWork(install));
            }
        }

        protected override void OnExecuteProgress(ExecuteProgressEventArgs args)
        {
            base.OnExecuteProgress(args);

            if (this.cancelRequested)
            {
                args.Cancel = true; // ask Burn to stop; the outcome arrives in OnApplyComplete
            }

            if (this.ProgressForm != null)
            {
                int percent = args.OverallPercentage;
                this.RunOnUi(() => this.ProgressForm.ReportProgress(percent));
            }
        }

        // Cancellable progress events the engine may raise while the apply
        // phase runs: a user cancellation is propagated through them so Burn
        // stops on its own and reports the outcome in OnApplyComplete.
        protected override void OnProgress(ProgressEventArgs args)
        {
            base.OnProgress(args);

            if (this.cancelRequested)
            {
                args.Cancel = true;
            }
        }

        protected override void OnCacheAcquireProgress(CacheAcquireProgressEventArgs args)
        {
            base.OnCacheAcquireProgress(args);

            if (this.cancelRequested)
            {
                args.Cancel = true;
            }
        }

        protected override void OnCacheVerifyProgress(CacheVerifyProgressEventArgs args)
        {
            base.OnCacheVerifyProgress(args);

            if (this.cancelRequested)
            {
                args.Cancel = true;
            }
        }

        protected override void OnApplyComplete(ApplyCompleteEventArgs args)
        {
            base.OnApplyComplete(args);

            // Burn fires this only after the whole apply phase (elevation,
            // caching, execution, registration) has finished; the execute
            // phase alone does not cover it.
            this.applyActive = false;
            this.Result = args.Status;
            if (args.Status >= 0 && args.Restart == ApplyRestart.RestartInitiated)
            {
                // Burn is restarting the machine itself to finish the job:
                // report the initiated reboot, not a plain success.
                this.Result = Win32RebootInitiated;
            }
            else if (args.Status >= 0 && args.Restart == ApplyRestart.RestartRequired)
            {
                // A package asked Burn to restart the machine to finish the
                // job: a plain success would hide the pending reboot, so
                // report the reboot instead.
                this.Result = Win32RebootRequired;
            }

            this.Finish();
        }

        void Finish()
        {
            if (this.ProgressForm != null)
            {
                bool install = this.installAction;
                int result = this.Result;
                this.RunOnUi(() =>
                {
                    // Set up the result page before showing: on the paths
                    // where Plan() never ran (a failed detection or plan)
                    // the form is created hidden and this is the first
                    // time it becomes visible, so it must not flash the
                    // intermediate "installing" state first.  For the
                    // normal flow, where Plan() already showed it, Show()
                    // is a no-op and only the page swaps over.
                    this.ProgressForm.ShowResult(install, result);
                    this.ProgressForm.Show();
                });
            }

            if (this.ProgressForm == null || this.ProgressForm.Passive)
            {
                this.ExitApplication();
            }
        }

        internal void ExitApplication()
        {
            if (this.exitInProgress)
            {
                return;
            }

            this.exitInProgress = true;
            this.RunOnUi(() =>
            {
                if (this.ProgressForm != null)
                {
                    this.ProgressForm.Close();
                }

                if (this.OptionForm != null)
                {
                    this.OptionForm.Close();
                }

                // Ends the Run() message loop on the STA thread the base
                // class started; Run() then quits the engine.
                Application.Exit();
            });
        }

        internal static void OpenUrl(string url)
        {
            try
            {
                Process.Start(new ProcessStartInfo(url) { UseShellExecute = true });
            }
            catch (Exception)
            {
                // No browser available; ignore.
            }
        }
    }
}
