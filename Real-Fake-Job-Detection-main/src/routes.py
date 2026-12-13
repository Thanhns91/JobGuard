"""One route map for navigation, samples and canonical URLs."""
from urllib.parse import urlencode

PAGES = {
    'home': 'Trang chủ',
    'explore': 'Khám phá dữ liệu',
    'check': 'Kiểm tra AI',
    'guide': 'Hướng dẫn',
}


def requested_route(params):
    nav = params.get('nav')
    if nav is None and params.get('sample') in ('real', 'fake'):
        return 'check'
    return nav if nav in PAGES else 'home'


def consume_sample(params):
    """Samples are one-shot input actions and must not override explicit routes."""
    route = requested_route(params)
    sample = params.get('sample')
    if 'sample' in params:
        del params['sample']
    return sample if route == 'check' and sample in ('real', 'fake') else None


def canonical_route(path):
    if path.startswith('/?'):
        return path
    route = path.strip('/') or 'home'
    if route not in PAGES:
        route = 'home'
    return '/' if route == 'home' else '/?' + urlencode({'nav': route})
