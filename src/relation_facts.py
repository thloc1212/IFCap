"""Syntactic attachments, with no curated objects, actions, colors, or templates."""


def attachments(doc):
    """Yield a directed lexical key, plus head and dependent token offsets."""
    nouns = {'NOUN','PROPN'}
    for i,(s,w,p,dep,j,_) in enumerate(doc):
        _,h,pos,_,g,_ = doc[j]
        if not w.isalnum() or not h.isalnum() or w==h:
            continue
        if dep in ('amod','nummod','compound') and pos in nouns:
            yield (h,dep,w),j,i
        if dep in ('nsubj','nsubjpass','dobj') and p in nouns and pos=='VERB':
            yield (h,'agent' if dep=='nsubj' else 'object',w),j,i
        if dep in ('acl','relcl') and pos in nouns and p=='VERB' and s.lower().endswith('ing'):
            yield (w,'agent',h),i,j
        if dep=='pobj' and p in nouns and pos=='ADP' and doc[g][2] in nouns|{'VERB'}:
            yield (doc[g][1],'prep:'+h,w),g,i


def sentence(doc):
    return {x for x,_,_ in attachments(doc)}


def alternatives(x,y):
    a,b,c=x
    u,v,w=y
    return ((a==u and c!=w and b==v) or (c==w and a!=u and b==v) or
            (a==u and c==w and b!=v and (b.startswith('prep:') and v.startswith('prep:') or
                                          {b,v}=={'agent','object'})))


def phrases(doc, text):
    """Original continuous spans. Prefer the shortest occurrence for duplicate keys."""
    result = {}
    for key,a,b in attachments(doc):
        i,j = sorted((a,b))
        if j-i>5:
            continue
        span = text[doc[i][5]:doc[j][5]+len(doc[j][0])].lower()
        if key not in result or len(span)<len(result[key]):
            result[key] = span
    return result
