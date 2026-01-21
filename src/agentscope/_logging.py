import logging
import colorlog
import sys

logger = logging.getLogger()
def setup_logger(default_level=logging.INFO):
    handler = colorlog.StreamHandler(stream=sys.stdout)
    
    formatter = colorlog.ColoredFormatter(
        fmt='%(yellow)s[%(asctime)s %(log_color)s%(levelname)s %(green)s%(name)s%(reset)s%(yellow)s] %(white)s%(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
        reset=True,
        log_colors={
            'DEBUG':    'cyan',
            'INFO':     'red',
            'WARNING':  'red',
            'ERROR':    'purple',
            'CRITICAL': 'red,bg_white',
        }
    )
    
    handler.setFormatter(formatter)
    logging.basicConfig(
        level=default_level,
        handlers=[handler],
        force=True 
    )

setup_logger()