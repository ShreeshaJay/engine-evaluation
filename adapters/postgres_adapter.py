"""PostgreSQL 19 + pgvector 0.8.7; parameterized SQL and native aggregates.

pg_search 0.27.1 publishes binaries through PostgreSQL 18, not 19. The current
stable-Postgres primary track therefore explicitly uses shared external BM25.
"""
import json
import numpy as np
from opensearch import OpenSearchIndex,tokens


def predicate(filters=None):
    clauses=[]
    values=[]
    for field,value in (filters or {}).items():
        if field not in {'id','brand','color','brand_practical','color_practical','synthetic_value','synthetic_in_stock','lexical_tokens','category','category_key'}:
            raise ValueError('unknown SQL filter field')
        if field=='synthetic_value':
            for op,bound in value.items():
                clauses.append(field+{'lt':' < ','lte':' <= ','gt':' > ','gte':' >= '}[op]+'%s')
                values.append(bound)
        elif field=='lexical_tokens':
            clauses.append(field+' && %s::text[]')
            values.append(value)
        elif isinstance(value,list):
            clauses.append(field+' = ANY(%s)')
            values.append(value)
        else:
            clauses.append(field+' = %s')
            values.append(value)
    return ' AND '.join(clauses) or 'TRUE',values


class PostgresIndex(OpenSearchIndex):
    backend='postgres'
    external_bm25=True

    def __init__(self,endpoint='postgresql://postgres@127.0.0.1:5432/postgres',name='eng_esci',dim=768,ef_search=100):
        super().__init__(endpoint,name,dim,ef_search)
        import psycopg
        from pgvector.psycopg import register_vector
        if name not in {'eng_esci','eng_fixture'}:
            raise ValueError('unapproved table name')
        self.connection=psycopg.connect(endpoint,autocommit=True)
        self.connection.execute('CREATE EXTENSION IF NOT EXISTS vector')
        register_vector(self.connection)
        self.bulk_ingest=False

    def close(self):
        try:
            self.connection.close()
        finally:
            super().close()

    def create(self):
        self.connection.execute(f'CREATE TABLE {self.name} (id text PRIMARY KEY, text text, brand text, color text, brand_practical text, color_practical text, synthetic_value bigint, synthetic_in_stock boolean, lexical_tokens text[], vector vector({self.dim}))')
        for field in getattr(self,'category_fields',()):
            if field not in {'category','category_key'}:
                raise ValueError('unknown category column')
            self.connection.execute(f'ALTER TABLE {self.name} ADD COLUMN {field} text')
        self.bulk_ingest=True

    def upsert(self,rows,vectors):
        columns=['id','text','brand','color','brand_practical','color_practical','synthetic_value','synthetic_in_stock',*getattr(self,'category_fields',()),'lexical_tokens','vector']
        values=[tuple([row.get(k) for k in columns[:-2]]+[tokens(row.get('text','')),np.asarray(v,dtype=np.float32)]) for row,v in zip(rows,vectors)]
        if self.bulk_ingest:
            with self.connection.cursor().copy(f'COPY {self.name} ({",".join(columns)}) FROM STDIN') as copy:
                for row in values:
                    copy.write_row(row)
        else:
            sql=f'INSERT INTO {self.name} ({",".join(columns)}) VALUES ({",".join(["%s"]*len(columns))}) ON CONFLICT (id) DO UPDATE SET '+','.join(f'{c}=EXCLUDED.{c}' for c in columns if c!='id')
            with self.connection.cursor() as cursor:
                cursor.executemany(sql,values)

    def refresh(self):
        if self.bulk_ingest:
            self.connection.execute("SET maintenance_work_mem='8GB'")
            self.connection.execute('SET max_parallel_maintenance_workers=7')
            self.connection.execute(f'CREATE INDEX ON {self.name} USING hnsw (vector vector_ip_ops) WITH (m=16,ef_construction=128)')
            for field in ['brand','color','brand_practical','color_practical','synthetic_value','synthetic_in_stock',*getattr(self,'category_fields',())]:
                self.connection.execute(f'CREATE INDEX ON {self.name} ({field})')
            self.connection.execute(f'CREATE INDEX ON {self.name} USING gin (lexical_tokens)')
            self.bulk_ingest=False
        self.connection.execute(f'ANALYZE {self.name}')
        return {'rows':self.connection.execute(f'SELECT count(*) FROM {self.name}').fetchone()[0]}

    def vector(self,query,k=100,filters=None):
        where,params=predicate(filters)
        vector=np.asarray(query,dtype=np.float32)
        with self.connection.transaction():
            # Iterative scans retain selective-filter recall; no post-top-k filter.
            self.connection.execute("SELECT set_config('hnsw.ef_search',%s,true)",(str(min(1000,max(k,self.ef_search))),))
            self.connection.execute("SET LOCAL hnsw.iterative_scan='strict_order'")
            self.connection.execute("SET LOCAL hnsw.max_scan_tuples=200000")
            rows=self.connection.execute(f'SELECT id,-(vector <#> %s) FROM {self.name} WHERE {where} ORDER BY vector <#> %s LIMIT %s',[vector,*params,vector,k]).fetchall()
        return [(r[0],float(r[1])) for r in rows]

    def lexical(self,*args,**kwargs):
        raise NotImplementedError('Shared external BM25 track')

    def facets(self,text=None,filters=None,practical=False,fields=None,limit=20,include_ranges=True):
        filters=dict(filters or {})
        if text is not None:
            filters['lexical_tokens']=tokens(text)
        result={}
        for field in fields or (['brand_practical','color_practical'] if practical else ['brand','color']):
            if field not in {'brand','color','brand_practical','color_practical','category','category_key'} or not 1<=limit<=1000:
                raise ValueError('invalid facet field or limit')
            where,params=predicate({k:v for k,v in filters.items() if k not in {field,field.removesuffix('_practical')}})
            rows=self.connection.execute(f'SELECT {field},count(*) FROM {self.name} WHERE ({where}) AND {field} IS NOT NULL GROUP BY {field} ORDER BY count(*) DESC,{field} COLLATE "C" ASC LIMIT {limit}',params).fetchall()
            missing=0 if practical else self.connection.execute(f'SELECT count(*) FROM {self.name} WHERE ({where}) AND {field} IS NULL',params).fetchone()[0]
            result[field]={'buckets':[{'key':key,'doc_count':count} for key,count in rows],'missing_count':missing}
        if not include_ranges:
            return result
        where,params=predicate({k:v for k,v in filters.items() if k!='synthetic_value'})
        ranges=list(zip([0,10000,25000,50000,75000],[10000,25000,50000,75000,100000]))
        counts=self.connection.execute('SELECT '+','.join(f'count(*) FILTER (WHERE synthetic_value >= {a} AND synthetic_value < {b})' for a,b in ranges)+f' FROM {self.name} WHERE {where}',params).fetchone()
        result['synthetic_value']={'synthetic':True,'buckets':[{'from':a,'to':b,'doc_count':count} for (a,b),count in zip(ranges,counts)]}
        return result

    def patch(self,patches):
        with self.connection.transaction():
            for patch in patches:
                fields=[k for k in patch if k!='id']
                if not set(fields)<= {'color','color_practical','synthetic_value','synthetic_in_stock',*getattr(self,'category_fields',())}:
                    raise ValueError('patch outside declared workload')
                self.connection.execute(f'UPDATE {self.name} SET '+','.join(k+'=%s' for k in fields)+' WHERE id=%s',[*[patch[k] for k in fields],patch['id']])

    def delete(self,ids):
        return self.connection.execute(f'DELETE FROM {self.name} WHERE id=ANY(%s)',(list(ids),)).rowcount

    def params(self):
        return {'engine_version':'PostgreSQL 19.0; pgvector 0.8.7','index':self.name,'endpoint':self.endpoint,'ef_search':min(1000,self.ef_search),'iterative_scan':'strict_order','max_scan_tuples':200000,'m':16,'ef_construction':128,'quantization':'none','external_bm25':True,'count':len(self.ids) if self.ids else None}
