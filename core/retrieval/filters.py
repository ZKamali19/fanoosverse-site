from datetime import datetime, time
from qdrant_client import models
from .contract import Filters
 
_LIST_FIELDS = ("location", "domain", "seniority", "work_mode", "employment_type")
 
def build_filter(f: Filters | None) -> models.Filter | None:
    f = f or Filters()
    must = []
    for field in _LIST_FIELDS:
        values = getattr(f, field)
        if values:
            must.append(
                models.FieldCondition(key=field, match=models.MatchAny(any=values)))
    if f.salary_min is not None:
        must.append(
            models.FieldCondition(key="salary_min", range=models.Range(gte=f.salary_min)))
    if f.experience_years_max is not None:
        must.append(
            models.FieldCondition(
                key="experience_years_min",
                range=models.Range(lte=f.experience_years_max),))
    if f.collected_after is not None:
        must.append(
            models.FieldCondition(
                key="collected_at",
                range=models.DatetimeRange(
                    gte=datetime.combine(f.collected_after, time.min)),))
        
    # expired ads are hidden by default (payloads without the field still pass)

    must_not = []
    if not f.include_expired:
        must_not.append(
            models.FieldCondition(key="is_expired", match=models.MatchValue(value=True)))
    if not must and not must_not:
        return None
    return models.Filter(must=must or None, must_not=must_not or None)