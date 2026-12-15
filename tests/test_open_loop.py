"""A deliberately slow server exposes closed-loop and omitted-error mistakes."""
import asyncio
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from open_loop import measure


class OpenLoopTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        async def slow(reader,writer):
            try:
                while True:
                    headers=await reader.readuntil(b'\r\n\r\n')
                    length=next(int(x.split(b':',1)[1]) for x in headers.split(b'\r\n') if x.lower().startswith(b'content-length:'))
                    await reader.readexactly(length)
                    await asyncio.sleep(.1)
                    writer.write(b'HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}')
                    await writer.drain()
            except (asyncio.IncompleteReadError,ConnectionError):
                pass
            finally:
                writer.close()
        self.server=await asyncio.start_server(slow,'127.0.0.1',0)
        self.url='http://127.0.0.1:'+str(self.server.sockets[0].getsockname()[1])

    async def asyncTearDown(self):
        self.server.close()
        await self.server.wait_closed()

    async def test_offered_arrivals_survive_saturation(self):
        rows,summary=await measure(self.url,[{}],200,1,warmup=.1,duration=.3)
        self.assertGreaterEqual(summary['scheduled'],59)
        self.assertLessEqual(summary['scheduled'],61)
        self.assertGreater(summary['status_counts'].get('queue_rejected',0),0)
        self.assertGreater(summary['error_fraction'],.5)
        self.assertTrue(any(r['queue_ms']>10 for r in rows if r['status']=='ok'))
        self.assertEqual(summary['warmup_scheduled'],20)
        self.assertEqual(sum(summary['warmup_status_counts'].values()),20)
        self.assertGreater(summary['warmup_status_counts'].get('queue_rejected',0),0)
        self.assertTrue(all(r['arrival']>=.1 for r in rows))

    async def test_deadline_timeouts_count_as_failures(self):
        rows,summary=await measure(self.url,[{}],50,6,warmup=0,duration=.12,deadline=.01)
        self.assertEqual(summary['status_counts'].get('timeout'),6)
        self.assertEqual(summary['success_qps'],0)
        self.assertTrue(all(r['latency_ms']>=0 and r['queue_ms']>=0 for r in rows))


if __name__=='__main__':
    unittest.main()
