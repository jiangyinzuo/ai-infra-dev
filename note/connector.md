
Connector: 分Scheduler和Worker侧。

Scheduler做block管理token管理命中管理。
Worker做KVCache传输。wait for save, start load

MultiConnector: 上游会写死特性叠加的正确性，比如一定要先ConnectorA，后ConnectorB
