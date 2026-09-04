import queue
import threading

import numpy as np


class PrefetchDataLoader:
    def __init__(self, dataset, indices=None, batch_size=64, shuffle=True,
                 augment=False, drop_last=False, num_workers=4, prefetch=2, seed=0):
        self.dataset = dataset
        self.indices = list(indices) if indices is not None else list(range(len(dataset)))
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.augment = augment
        self.drop_last = drop_last
        self.num_workers = max(1, int(num_workers))
        self.prefetch = max(1, int(prefetch))
        self.seed = seed

        self._np_rng = np.random.default_rng(seed)

    def __len__(self):
        n = len(self.indices)
        if self.drop_last:
            return n // self.batch_size
        return (n + self.batch_size - 1) // self.batch_size

    def _plan_batches(self):
        indices = list(self.indices)
        if self.shuffle:
            self._np_rng.shuffle(indices)

        batches = []
        for start in range(0, len(indices), self.batch_size):
            chunk = indices[start:start + self.batch_size]
            if self.drop_last and len(chunk) < self.batch_size:
                break
            if chunk:
                batches.append(chunk)
        return batches

    def __iter__(self):
        batches = self._plan_batches()

        work_q = queue.Queue()
        result_q = queue.Queue(maxsize=self.num_workers * self.prefetch)
        stop_event = threading.Event()

        for batch_idx in batches:
            work_q.put(batch_idx)
        for _ in range(self.num_workers):
            work_q.put(None)

        workers = []
        for worker_id in range(self.num_workers):
            worker_seed = int(self._np_rng.integers(0, 2**31 - 1))
            t = threading.Thread(
                target=self._worker_loop,
                args=(work_q, result_q, stop_event, worker_seed),
                daemon=True,
            )
            t.start()
            workers.append(t)

        try:
            for _ in range(len(batches)):
                item = result_q.get()
                if isinstance(item, BaseException):
                    stop_event.set()
                    raise item
                yield item
        finally:
            stop_event.set()
            while True:
                try:
                    work_q.get_nowait()
                except queue.Empty:
                    break
            for t in workers:
                t.join(timeout=2.0)

    def _worker_loop(self, work_q, result_q, stop_event, worker_seed):
        rng = np.random.default_rng(worker_seed)
        image_size = self.dataset.image_size

        while not stop_event.is_set():
            try:
                batch_idx = work_q.get(timeout=0.5)
            except queue.Empty:
                continue
            if batch_idx is None:
                return
            try:
                imgs = np.empty(
                    (len(batch_idx), image_size, image_size, 3),
                    dtype=np.float32,
                )
                labels = np.empty((len(batch_idx),), dtype=np.int64)
                for i, idx in enumerate(batch_idx):
                    img, label = self.dataset.get_item(idx)
                    if self.augment:
                        img = self._augment(img, rng)
                    imgs[i] = img
                    labels[i] = label
                result_q.put((imgs, labels))
            except BaseException as error:
                result_q.put(error)
                return

    @staticmethod
    def _augment(img, rng):
        h, w, _ = img.shape
        if rng.random() < 0.5:
            img = img[:, ::-1, :]
        pad = max(1, h // 8)
        padded = np.pad(img, ((pad, pad), (pad, pad), (0, 0)), mode="reflect")
        top = int(rng.integers(0, 2 * pad + 1))
        left = int(rng.integers(0, 2 * pad + 1))
        img = padded[top:top + h, left:left + w, :]
        return np.ascontiguousarray(img)
