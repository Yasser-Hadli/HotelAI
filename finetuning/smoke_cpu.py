"""Run three synthetic bookings through the official adapter, without test labels."""
import json
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import torch
from finetuning.predict import predict


def main():
    torch.set_num_threads(min(4, torch.get_num_threads()))
    booking = {
        'hotel': 'City Hotel', 'arrival_date': '2017-07-15', 'lead_time': 30,
        'stays_in_weekend_nights': 1, 'stays_in_week_nights': 2, 'adults': 2,
        'children': 0, 'babies': 0, 'meal': 'BB', 'market_segment': 'Online TA',
        'distribution_channel': 'TA/TO', 'reserved_room_type': 'A',
    }
    cases = [booking, booking | {'lead_time': 180, 'stays_in_week_nights': 5},
             booking | {'hotel': 'Resort Hotel', 'lead_time': 5, 'market_segment': 'Direct', 'distribution_channel': 'Direct'}]
    for index, case in enumerate(cases, 1):
        print(json.dumps({'case': index, 'booking': case, 'prediction': predict(case)}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
