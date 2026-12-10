"""Fictional FPL responses shared by isolated integration tests."""

def bootstrap():
    return {"teams": [{"id": 1, "name": "Example FC"}, {"id": 2, "name": "Sample United"}],
            "events": [{"id": 1, "deadline_time": "2026-12-03T18:00:00Z", "is_current": True},
                       {"id": 2, "deadline_time": "2026-12-13T18:00:00Z", "is_next": True}],
            "elements": [{"id": 1, "first_name": "Alex", "second_name": "Example", "team": 1,
                          "element_type": 3, "now_cost": 75, "total_points": 100,
                          "status": "d", "news": "Fictional training update", "chance_of_playing_next_round": 0}]}


def fixtures():
    return [{"id": 1, "event": 2, "team_h": 1, "team_a": 2, "started": False, "finished": False,
             "kickoff_time": "2026-12-14T15:00:00Z", "team_h_difficulty": 2, "team_a_difficulty": 4}]

