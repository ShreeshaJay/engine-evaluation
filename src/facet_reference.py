"""Exact client-side facet reference; its CPU/RAM cost belongs to serving host."""
from array import array
from collections import defaultdict
import re
import unicodedata
import numpy as np
import pandas as pd


def canonical_tokens(text):
    return sorted(set(re.findall(r'[^\W_]+',unicodedata.normalize('NFC',text).casefold())))


class FacetReference:
    def __init__(self,frame):
        self.frame=frame
        self.codes={}
        self.values={}
        for field in ['brand','color','brand_practical','color_practical','category','category_key']:
            if field in frame:
                codes,values=pd.factorize(frame[field],sort=True)
                self.codes[field]=codes
                self.values[field]=values.to_numpy()
        self.numeric=frame.synthetic_value.to_numpy(copy=True)
        self.stock=frame.synthetic_in_stock.to_numpy(copy=True)
        self.postings=None
        self._row_by_id=None
        self._value_codes={}

    def apply_patches(self,patches):
        """Maintain the serving-side facet mirror after acknowledged partial writes.

        Caller serializes mirror reads/writes. This is a two-system propagation,
        not an atomic distributed transaction or a native engine capability.
        """
        if self._row_by_id is None:
            self._row_by_id={str(value):i for i,value in enumerate(self.frame.id)}
        for patch in patches:
            row=self._row_by_id[patch['id']]
            for field,value in patch.items():
                if field=='id':
                    continue
                if field=='synthetic_value':
                    self.numeric[row]=value
                elif field=='synthetic_in_stock':
                    self.stock[row]=value
                elif field in self.codes:
                    if value is None:
                        self.codes[field][row]=-1
                        continue
                    if field not in self._value_codes:
                        self._value_codes[field]={v:i for i,v in enumerate(self.values[field])}
                    mapping=self._value_codes[field]
                    if value not in mapping:
                        mapping[value]=len(self.values[field])
                        self.values[field]=np.append(self.values[field],value)
                    self.codes[field][row]=mapping[value]
                else:
                    raise ValueError('Unsupported mirror patch field')

    def build_lexical(self):
        postings=defaultdict(lambda:array('I'))
        for i,text in enumerate(self.frame.text):
            for token in canonical_tokens(text):
                postings[token].append(i)
        self.postings={token:np.asarray(ids,dtype=np.int32) for token,ids in postings.items()}

    def mask(self,filters=None,text=None,exclude=None):
        mask=np.ones(len(self.frame),dtype=bool)
        if text is not None:
            if self.postings is None:
                raise RuntimeError('canonical lexical postings have not been built')
            mask[:]=False
            for token in canonical_tokens(text):
                mask[self.postings.get(token,[])]=True
        for field,value in (filters or {}).items():
            if field==exclude or (exclude and field==exclude.removesuffix('_practical')):
                continue
            if field=='synthetic_value':
                for op,bound in value.items():
                    mask &= {'lt':np.less,'lte':np.less_equal,'gt':np.greater,'gte':np.greater_equal}[op](self.numeric,bound)
            elif field=='synthetic_in_stock':
                mask &= self.stock==value
            elif field=='lexical_tokens':
                if self.postings is None:
                    raise RuntimeError('canonical lexical postings have not been built')
                lexical=np.zeros(len(self.frame),dtype=bool)
                for token in value:
                    lexical[self.postings.get(token,[])]=True
                mask &= lexical
            else:
                chosen=value if isinstance(value,list) else [value]
                eligible=np.flatnonzero(np.isin(self.values[field],chosen))
                mask &= np.isin(self.codes[field],eligible)
        return mask

    def facets(self,text=None,filters=None,practical=False,fields=None,limit=20,include_ranges=True):
        result={}
        fields=fields or (['brand_practical','color_practical'] if practical else ['brand','color'])
        for field in fields:
            # Selection field matches the facet's raw/practical representation.
            mask=self.mask(filters,text,field)
            codes=self.codes[field][mask]
            counts=np.bincount(codes[codes>=0],minlength=len(self.values[field]))
            nonzero=np.flatnonzero(counts)
            order=sorted(nonzero,key=lambda i:(-counts[i],self.values[field][i]))[:limit]
            result[field]={'buckets':[{'key':str(self.values[field][i]),'doc_count':int(counts[i])} for i in order],'missing_count':int((codes<0).sum()),'eligible':int(mask.sum())}
        if not include_ranges:
            return result
        mask=self.mask(filters,text,'synthetic_value')
        values=self.numeric[mask]
        result['synthetic_value']={'synthetic':True,'buckets':[{'from':a,'to':b,'doc_count':int(((values>=a)&(values<b)).sum())} for a,b in zip([0,10000,25000,50000,75000],[10000,25000,50000,75000,100000])]}
        return result
