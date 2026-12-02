from pathlib import Path
from tempfile import TemporaryDirectory
import ipaddress
import os
import sys
from uvicorn import run
from neural_forge.studio import create_app
from neural_forge.studio.runs import RunSupervisor

allow_log = Path(os.environ["NF_PHASE05_SMOKE_GUARD_LOG"])

def guard(event, arguments):
    if event == 'socket.getaddrinfo':
        host = arguments[0]
    elif event in ('socket.connect', 'socket.sendto') and isinstance(arguments[1], tuple):
        host = arguments[1][0]
    else:
        return
    if host is None or host == 'localhost':
        return
    try:
        if ipaddress.ip_address(host).is_loopback:
            return
    except (ValueError, TypeError):
        pass
    with allow_log.open("a", encoding="utf-8") as log:
        log.write("blocked\n")
    raise OSError('Offline fixture permits only loopback sockets')

sys.addaudithook(guard)
if __name__ == '__main__':
    port = int(os.environ.get("NF_PHASE05_SMOKE_PORT", "8766"))
    with TemporaryDirectory(prefix='neural-forge-release-smoke-') as directory:
        state = Path(directory)
        research = state / 'research'
        app = create_app(port=port, web_root=Path('studio/dist'), examples_root=Path('examples'),
                         draft_root=state/'drafts', product_root=state/'product',
                         research_root=research, runs=RunSupervisor(dataset_root=research))
        run(app, host='127.0.0.1', port=port, proxy_headers=False, access_log=False)
