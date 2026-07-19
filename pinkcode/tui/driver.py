from __future__ import annotations

import asyncio
import sys

from textual.drivers._writer_thread import WriterThread

if sys.platform == "win32":
    from textual.drivers import win32
    from textual.drivers.windows_driver import WindowsDriver as _BaseDriver
else:
    from textual.drivers.linux_driver import LinuxDriver as _BaseDriver


class PinkCodeDriver(_BaseDriver):
    """Same as the platform driver but without alternate screen switching.

    Output stays in the normal terminal buffer — after quit, the
    conversation history remains visible, just like Claude Code.
    """

    def start_application_mode(self) -> None:
        loop = asyncio.get_running_loop()

        if sys.platform == "win32":
            self._restore_console = win32.enable_application_mode()
            self._writer_thread = WriterThread(self._file)
            self._writer_thread.start()
            # skip: self.write("\x1b[?1049h")  # alt screen
            self._enable_mouse_support()
            self.write("\x1b[?25l")  # hide cursor
            self.write("\033[?1004h")  # focus in/out
            self.write("\x1b[>1u")  # kitty protocol
            self.flush()
            self._enable_bracketed_paste()
            self._event_thread = win32.EventMonitor(
                loop, self._app, self.exit_event, self.process_message
            )
            self._event_thread.start()
        else:
            super().start_application_mode()
            # The Linux driver writes \x1b[?1049h inside start_application_mode.
            # We run super() then undo the alt screen by switching back immediately.
            self.write("\x1b[?1049l")
            self.flush()

    def stop_application_mode(self) -> None:
        if sys.platform == "win32":
            self._disable_bracketed_paste()
            self.disable_input()
            self.write("\x1b[<u")
            self.write("\x1b[?25h")  # show cursor (skip alt screen off)
            self.write("\033[?1004l")  # disable focus
            self.flush()
        else:
            super().stop_application_mode()
