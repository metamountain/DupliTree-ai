namespace DuplitreeBA
{
    using System;
    using System.Windows.Forms;
    using WixToolset.BootstrapperApplicationApi;

    static class Program
    {
        [STAThread]
        static int Main()
        {
            Application.EnableVisualStyles();
            Application.SetCompatibleTextRenderingDefault(false);

            var application = new DuplitreeBA();
            ManagedBootstrapperApplication.Run(application);

            return 0;
        }
    }
}
