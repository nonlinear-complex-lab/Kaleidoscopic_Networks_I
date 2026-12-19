"""Run the two Figure 1 pulses and compare their final masks to the saved data."""
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'code'))
from flow import Pulse, net, start
from mixed import vec_mask


def main():
    graph, initial = start(seed=566)
    with (ROOT / 'data' / 'flow_angular.csv').open(newline='') as file:
        ref = {int(row['angle']): row for row in csv.DictReader(file)
               if float(row['T']) == 4.0}
    print(f'Initial state: {len(graph.K)} vertices, {initial.g.sum()} bonds. '
          f'Actuator: vertex {graph.ind + 1}.')
    for angle in (345, 346):
        run = Pulse(graph, initial, angle, amp=.90, T=4.0, h=.0125)
        lost = int((initial.g & ~run.g).sum())
        gained = int((~initial.g & run.g).sum())
        late = sum(event.end > 4.0 for event in run.events)
        largest = max(net.components(graph, run.g))
        row = ref[angle]
        if (vec_mask(run.g) != row['end_mask'] or
                (lost + gained, late, largest) !=
                tuple(int(row[k]) for k in ('D', 'S_off', 'largest'))):
            raise RuntimeError(f'Figure 1 reference check failed for {angle} degrees.')
        print(f'{angle} degrees: {lost} lost, {gained} formed, '
              f'{late} switches after release, largest component {largest}.')
    print('Both final graphs match data/flow_angular.csv.')


if __name__ == '__main__':
    main()
